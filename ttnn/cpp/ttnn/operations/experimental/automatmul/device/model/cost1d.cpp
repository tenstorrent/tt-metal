// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mode1d.py's price (see cost1d.hpp). Floating-point expressions keep the Python's operation order; ints stay
// int64 until the Python mixes them with floats; dict insertion orders are kept where they decide a sum or a tie.
// Parity: cpp-op/parity (cost trace replay of estimate / lower_bound / door_kresp / candidates / choose / plan and the
// planner's plan() with 1D on). The lru_caches of the Python are pure; the memos here only save time.
//
// What it prices: one 1D activation-multicast program (DESIGN §2.5): n = ceil(Nt / pcn) cores each own pcn weight
// columns; one in0 sender reads Mt x ibw activation pages per K block and multicasts them on NoC1 into the box; every
// core reads its own weight block on NoC0 (strips, or the in-place interleaved weight tile by tile), computes, and
// writes its output after the last block. A price is T in us at one AICLK f.
// Structure of the estimate (simulate):
// - Per K block terms (us at f): in0 read rd0 + first response L0, multicast mc0 + flag fl0, the receivers' credit
//   chain cred, the strip read (core time rd1c = max of link / request / per-reader bounds, channel time rd1ch),
//   compute t_blk. The independent resources of one loop are maxed (each is a bound on the same work); serial steps
//   of one chain are summed (a block's issue, read, multicast and flag run one after the other on one RISC).
// - Strip weights: P8's closed form (DESIGN §2.39): the steady period lam is the max over the loops' cycle means
//   (compute, the in0 sender, the strip read, the CB slot loops); C_last is the latest max-plus path through the
//   chains. The block loop (debug hook 1D_SIM=1) is the reference.
// - In-place interleaved weight (il): ILCF2's whole-run bound (DESIGN §2.33 round 13) plus round 19's barrier tail,
//   maxed with the in0 sender's chain (IL0, round 15) and round 17's edge (a).
// - Output: the writer's tail after the last block (per subblock issue, the DRAM doors' write pace, the closing ack).
// - T = max(period1d(span): the 1D launch gap (FIT-3b), the in-replay dispatch floor) (FLR,
//   DESIGN §2.27).
// Units: per-block terms are us at f; ILCF2 and the door / NoC terms count AICLK cycles (fk = f x 1e3 cycles per us
// converts); DRAM channel rates are fixed in GB/s (noc::CH_GBPS), so their cycle cost grows with f.
// Clock: estimate() solves f = clk::clock(busy / T(f)) (clk::solve_clock, regula falsi, DESIGN §1.8 / §2.0), busy =
// compute busy cycles x clk::duty_k (FPU duty; FIT2c: every 1D plan) x clk::in0_k (the activation's format, CAL2) +
// clk::k_dram_b() per DRAM byte + clk::k_noc_b() per NoC-only byte (DESIGN §2.72). The il closed form uses clk::fixed_clock (T is a max of a + b / f terms). lower_bound prices at F_MAX (no
// term grows with f).

#include "cost1d.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <cstdlib>
#include <functional>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "clock.hpp"
#include "cost2d.hpp"
#include "cost2d_internal.hpp"
#include "cost_bands.hpp"
#include "plan_bands.hpp"  // py_round
#include "il_req.hpp"  // IBW: the request-level il read (the refinement of 1D il candidates)
#include "plan_pool.hpp"  // PLAN2

namespace ttnn::experimental::prim::automatmul::cost1d {

namespace c2 = cost2d::internal;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NEG = -INF;

// _cost2d.C at its defaults (AMM_2D_NOC on) as _mode1d reads it. Sources: the constants register of 2026-11-24
// (fp_model/CONSTANTS_REGISTER.md, class MECH = one mechanism isolated, COMP = composite / effective / fitted) and the
// MEAS_dm (DM) / MEAS_cp (CP) sections it cites.
namespace C {
constexpr double F_MAX = 1.35;  // GHz: the AICLK cap (= clk::F_MAX). Spec: CAT CLK-1, DESIGN §1.8
// L_PAGE_DRAM: first response of a lone 2 KB DRAM page, us (the in0 block's latency L0). Measured: DM s4 (576-625
// cycles), s10.6 (MECH). L_PAGE_L1: first response + barrier of an L1 page block, us (the 500-cycle intercept of
// 500 + 34 x pages). FITTED: DM s10D intercept (COMP). C_PG_L1: the amm sender's L1 page issue loop, cycles per page.
// Measured: DM s10D (MECH). CH_PG_GBPS: in0 bank-balance cap per channel (8 x 54.5 x balance). FITTED: DM s2 run A,
// median channel of placement-blind readers (COMP). FIT2 (DESIGN §2.48 piece 6): the derived channel rate (62.7)
// moved q27_qkvg_p2k prep d1-d2 to a 2D split measured 2.6-3.6 % slower (exabox 289930): kept (F, open). §2.0, §2.18 N14
constexpr double L_PAGE_DRAM = 0.43, L_PAGE_L1 = 0.37, C_PG_L1 = 34.0, CH_PG_GBPS = 54.5;
// L_RD_IN1: first response + barrier of a strip block, us (L1 below). FITTED: DM s2 run B intercept, 328-482 cycles
// (COMP). (FIT2, DESIGN §2.48: C_REQ_IN1 66, a strip request under the in0 burst, FITTED in situ, removed: it was only
// the fallback when no request time is passed, and NOC1D / IN1_CH_SHARE always pass cost2d's in1_req_us.) C_REQ1_ALONE: a strip
// request with no in0 DRAM stream, cycles: FITTED (W8 job 221532), no longer read here (FIT2, DESIGN §2.48: the lower
// bound takes the reader's issue per request, C_ISS1_REQ (K); cost2d keeps its own copy in in1_req_us). RD1_GBPS 30
// GB/s: the per-reader strip cap (a core's block bytes / 30 GB/s). FITTED: DM s2B / s10C in situ, 20-24 B/clk (COMP).
// FIT2 (DESIGN §2.48 piece 6): the issue-chain replacement under-prices the blind sub-device readers (sub86o prep on
// a 7-west die +31 % measured, exabox 289930): the cap holds a mechanism the chain lacks; kept (F, open)
constexpr double L_RD_IN1 = 0.32, RD1_GBPS = 30.0;
constexpr double LINK_B_CLK = noc::LINK_B;  // B per AICLK cycle on one NoC link (64: one flit per cycle). Spec: NOC-1
// H_WRONG: hops a multicast reserves from the wrong corner: the whole 17 x 12 ring, 16 + 11. Derived: NoC geometry;
// measured DM s3 (705-714 cycles per 16 KB). Used when the sender is not at the box's SE corner
constexpr double H_WRONG = 27;
// Q_RD: reads outstanding before noc_async_read stalls (q_frac = min(1, Q_RD / pages): the share of a block still to
// issue when the read unstalls). FITTED: DM s10A (no stall alone up to 128; stalls only on a saturated path, COMP).
// MC_RESP_SLOW: the multicast's slowdown while the sender's own responses land: 1.0 = none. Measured: DM s10B (in situ
// no slowdown). C_ISS0_BLK: in0 sender RISC cycles per issued page segment (trid, flush, loop). Measured: W4d2, DM s16.
// C_ISS1_BLK / C_ISS1_REQ: strip reader RISC cycles per block / per request. Measured: DM s10B zones, which include
// ~20-40 cycles of zone overhead each (register note 8)
constexpr double Q_RD = 48, MC_RESP_SLOW = 1.0, C_ISS0_BLK = 106.0, C_ISS1_BLK = 270.0, C_ISS1_REQ = 30.0;
// (FIT2, DESIGN §2.48: MC_2S 160, FITTED, replaced by the receiver-port law where the in0 multicast is priced: 0.5 x a
// packet's 256 data cycles x the strip stream's overlap. MEAS_dm s10B's 418-459 vs 268-305 per 16 KB is +150 at full
// overlap; the law gives +128.)
// IN0_OWNSLOT: the sender's in0 slots are freed by its own core's compute (it does not wait for the others). Measured:
// DM s12. IN1_CH_SHARE: the strip request = C_REQ1_ALONE + the in0 page's mean residual service (cost2d in1_req_us),
// W11. Both are model switches at their defaults
constexpr bool IN0_OWNSLOT = true, IN1_CH_SHARE = true;
// C_NOCW: compute cycles lost per K block while NoC writes land in the core's L1 (unpack / pack share the L1 port with
// the landing in0 and in1 data). Measured: CP s4's direct probe (8 cores computing, unpaced 16 KB writes landing in
// their L1): +90 cycles per K block with one stream, 95-113 with two (ibw 4 / 8 / 16 alike); 100 = two streams (in0
// and in1 both land). PRV (DESIGN §2.42): was tagged FITTED (register class COMP); the probe isolates this quantity
constexpr double C_NOCW = 100.0;
// RTT_W_*_CYC: the idle write round trip of a subblock (DRAM / L1), C_WPG: write issue per 2 KB page; together the
// writer's closing ack after its last subblock (span_of). Measured: DM s1 (389 + 47.4 / page, 373 + 50.1; MECH); in
// the 1D price since N14 (DESIGN §2.18 N14 "The writer's closing barrier")
constexpr double RTT_W_DRAM_CYC = 389.0, RTT_W_L1_CYC = 373.0, C_WPG = 48.0;
// the amm in0 sender's compiled DRAM page issue loop, cycles per page (noc::C_ISS in0_amm 34; N11, DESIGN §2.18)
double C_ISS0_PG() { return noc::c_iss("in0_amm"); }
}  // namespace C

// AMM_1D_NOC default 1: the strip request priced as 2D's (C_REQ1_ALONE + the in0 residual; N2, DESIGN §2.18)
constexpr bool NOC1D = true;  // AMM_1D_NOC default 1
// TINY10 (DESIGN.md 2.97): the DRAM banks (Spec: Blackhole's 8 GDDR6 controllers) and the deepest block, in reads per
// reader per bank, at which the 1D on th-row tiles is offered (M, Galaxy 295720: the il read priced right up to 8)
constexpr int64_t IL_BANKS = 8, IL_D_TINY = 8;

// CH_MED: B per AICLK cycle per DRAM channel by request bytes, log-linear between points: tt-metal's interleaved
// weight read without a die geometry (tt_cfg) or outside the il price (trb, L1, sub-device, 1D_ILQ=0). FITTED: MEAS_dm
// s2 run A's median channel of placement-blind readers, assumed for this pattern [A] (not measured in it; DESIGN §2.29)
const std::vector<std::pair<double, double>>& CH_MED() {
    static const std::vector<std::pair<double, double>> v{{576, 34.0},   {1024, 36.4},  {1088, 36.75}, {2048, 40.5},
                                                          {3072, 41.6},  {4096, 42.05}, {8192, 40.6},  {16384, 39.45}};
    return v;
}
// REQ_EFF: the GDDR channel's efficiency by request size (1 / 2 / >= 4 KB requests run at 0.93 / 0.99 / 1.0 of its
// rate: 1.6 / 0.4 / 0 cycles per request at 1.35 GHz). Measured: MEAS_dm s10.6, DESIGN §1.4, §2.18 N14
const std::vector<std::pair<double, double>>& REQ_EFF() {
    static const std::vector<std::pair<double, double>> v{{1024, 0.93}, {2048, 0.99}, {4096, 1.0}};
    return v;
}

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }  // a >= 0, b > 0

// translated NoC x of the logical columns: 1-7, then 10 on (the DRAM column at x 8-9 adds 2 hops). Spec: model2d_x
// [D] (register, _mode1d TRANSLATED_COLS); only span_hops reads it (the reservation span is in translated columns)
std::vector<int> translated_cols(int gx) {
    std::vector<int> c;
    for (int x = 1; x <= 7; ++x) {
        c.push_back(x);
    }
    for (int x = 10; x < 10 + std::max(0, gx - 7); ++x) {
        c.push_back(x);
    }
    c.resize(std::min<size_t>(c.size(), gx));
    return c;
}

// _geometry(geo).phys_x: the measured columns when given (and long enough), else the anchor's on the standard map
std::vector<int> phys_cols(const Geo& g) {
    if (g.phys_x && int(g.phys_x->size()) >= g.gx) {
        return std::vector<int>(g.phys_x->begin(), g.phys_x->begin() + g.gx);
    }
    std::map<Core, std::array<uint32_t, 4>> co;  // standard_coords(gx, gy)
    const auto tc = translated_cols(g.gx);
    for (int x = 0; x < g.gx; ++x) {
        for (int y = 0; y < g.gy; ++y) {
            co[{uint32_t(x), uint32_t(y)}] = {uint32_t(tc[x]), uint32_t(2 + y), uint32_t(tc[x]), uint32_t(2 + y)};
        }
    }
    return cost::phys_columns(g.east, g.gx, co);
}

// a small pure-function memo (the Python's lru_caches). PLAN1 (planning time): looked up by a tuple of references
// (std::forward_as_tuple; the same element comparisons as K's), so a hit copies no Geo / Segs vectors; K is built only
// on a miss. PLAN2 (DESIGN.md 2.118): process-wide (each use is a function of its key only), shared by the planner's
// threads, each value computed once: the first thread to miss a key computes it outside the lock, the others wait for
// it (a failed computation is not kept: its exception goes to the threads waiting on it, the next miss computes again)
template <typename K, typename V>
class Memo {
public:
    explicit Memo(size_t cap = 8192) : cap_(cap) {}  // cap 0: never cleared (callers may keep references)
    template <typename Q, typename F>
    std::shared_ptr<const V> get(const Q& q, F&& f) {
        std::shared_ptr<Slot> sl;
        bool own = false;
        {
            std::lock_guard<std::mutex> g(mu_);
            auto it = m_.find(q);
            if (it != m_.end()) {
                sl = it->second;
            } else {
                if (cap_ && m_.size() >= cap_) {
                    m_.clear();
                }
                sl = std::make_shared<Slot>();
                m_.emplace(K(q), sl);
                own = true;
            }
        }
        if (own) {
            try {
                auto v = std::make_shared<const V>(f());
                {
                    std::lock_guard<std::mutex> g(sl->mu);
                    sl->v = v;
                    sl->done = true;
                }
                sl->cv.notify_all();
                return v;
            } catch (...) {
                {
                    std::lock_guard<std::mutex> g(mu_);
                    auto it = m_.find(q);
                    if (it != m_.end() && it->second == sl) {
                        m_.erase(it);
                    }
                }
                {
                    std::lock_guard<std::mutex> g(sl->mu);
                    sl->err = std::current_exception();
                    sl->done = true;
                }
                sl->cv.notify_all();
                throw;
            }
        }
        std::unique_lock<std::mutex> l(sl->mu);
        sl->cv.wait(l, [&] { return sl->done; });
        if (sl->err) {
            std::rethrow_exception(sl->err);
        }
        return sl->v;
    }

private:
    struct Slot {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<const V> v;
        std::exception_ptr err;
    };
    size_t cap_;
    std::mutex mu_;
    std::map<K, std::shared_ptr<Slot>, std::less<>> m_;
};

using LayKey = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, int>;

// HANG1-1 (DESIGN.md §2.68): a sub-device view's local row y is die row y + oy, so the response routes (bank endpoint ->
// slice core) and the near placement's hops run to die row y + 2 + oy, as Geo::phys and the link terms do. Debug hook
// 1D_SDOY=0: the earlier y + 2 (A / B only). The full die (oy 0) is unchanged either way.
bool sdoy_enabled() {  // (read once per debug::set generation, per thread)
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("1D_SDOY", "1") != "0";
        gen = g;
    }
    return on;
}

std::optional<Layout> layout_impl(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                                  bool corner, int oyr) {
    const int64_t gxg = geo.gx, gyg = geo.gy;
    const int64_t n = cdiv(Nt, pcn);
    if (n > gxg * gyg) {
        return std::nullopt;
    }
    const auto px = phys_cols(geo);
    auto phys = [&](const Core& c) { return XY{px[c.first], int(c.second) + 2 + oyr}; };  // oyr: HANG1-1
    // FIT2 piece 8: the placement's own columns (the model's under the harvest margin), the routes on px
    const std::vector<int> pxp = geo.place_x && int(geo.place_x->size()) >= geo.gx ? *geo.place_x : px;
    auto phys_pl = [&](const Core& c) { return XY{pxp[c.first], int(c.second) + 2 + oyr}; };
    std::vector<std::vector<std::pair<int, int64_t>>> sl(n);  // (bank, width) per slice
    for (int64_t i = 0; i < n; ++i) {
        const int64_t n0 = i * pcn, n1 = std::min(Nt, (i + 1) * pcn);
        for (const auto& [c0, w, b] : segs) {
            if (std::max(n0, c0) < std::min(n1, c0 + w)) {
                sl[i].emplace_back(int(b), std::min(n1, c0 + w) - std::max(n0, c0));
            }
        }
    }
    std::vector<int> major(n);
    for (int64_t i = 0; i < n; ++i) {
        if (sl[i].empty()) {
            throw std::invalid_argument("cost1d::layout: a slice without weight columns");
        }
        // max(s, key=(width, -bank)): the first maximal entry
        auto best = sl[i][0];
        for (size_t j = 1; j < sl[i].size(); ++j) {
            const auto& t = sl[i][j];
            if (std::make_pair(t.second, -t.first) > std::make_pair(best.second, -best.first)) {
                best = t;
            }
        }
        major[i] = best.first;
    }
    Layout L;
    // rows: each bank's slices in its NoC0 endpoint's row (die row = NoC y - 2), on its side of the DRAM column (x 9),
    // east first, so its responses share no link where the slices align with the banks (DESIGN §2.5, NOC-27)
    if (place == Place::Rows) {
        // HANG1 (DESIGN.md §4 FIT2-5): the die row in the view's rows (- oy), one cursor per (row, side): banks whose rows
        // clamp to one view row share its cores (mode1d_program.cpp place_slices, the same rule; 290810's hang was two
        // banks' slices on the same cores)
        std::vector<std::optional<Core>> holder(n);
        std::map<std::pair<int64_t, bool>, size_t> used;
        for (int b = 0; b < 8; ++b) {
            const auto [ex, ey] = noc::EP_NOC0[b];
            const int64_t row = std::clamp<int64_t>(int64_t(ey) - 2 - geo.oy, 0, gyg - 1);
            std::vector<Core> cores;
            for (int64_t x = 0; x < gxg; ++x) {
                const Core c{uint32_t(x), uint32_t(row)};
                if ((phys_pl(c).first < 9) == (ex == 0)) {
                    cores.push_back(c);
                }
            }
            std::stable_sort(cores.begin(), cores.end(),
                             [&](const Core& a, const Core& c) { return -phys_pl(a).first < -phys_pl(c).first; });
            std::vector<int64_t> mine;
            for (int64_t i = 0; i < n; ++i) {
                if (major[i] == b) {
                    mine.push_back(i);
                }
            }
            size_t& k0 = used[{row, ex == 0}];
            if (k0 + mine.size() > cores.size()) {
                return std::nullopt;
            }
            for (size_t k = 0; k < mine.size(); ++k) {
                holder[mine[k]] = cores[k0 + k];
            }
            k0 += mine.size();
        }
        uint32_t mx = 0, my = 0;
        for (const auto& c : holder) {
            mx = std::max(mx, c->first);
            my = std::max(my, c->second);
            L.holder.push_back(*c);
        }
        L.bx = mx + 1;
        L.by = my + 1;
        Core snd = L.holder[0];  // max by (y, x): the first maximal
        for (const auto& c : L.holder) {
            if (std::make_pair(c.second, c.first) > std::make_pair(snd.second, snd.first)) {
                snd = c;
            }
        }
        L.snd = snd;
        L.ok = snd == Core{L.bx - 1, L.by - 1};
    } else {
        const auto cl = core_layout(n, {uint32_t(gxg), uint32_t(gyg)}, corner);
        L.snd = cl.snd;
        L.bx = cl.gx;
        L.by = cl.gy;
        L.ok = corner;
        if (place == Place::Near) {
            std::vector<std::tuple<int, int64_t, int64_t>> pairs;
            for (int64_t i = 0; i < n; ++i) {
                for (size_t k = 0; k < cl.work.size(); ++k) {
                    pairs.emplace_back(cost::Geometry::hops0(noc::EP_NOC0[major[i]], phys_pl(cl.work[k])), i, int64_t(k));
                }
            }
            std::sort(pairs.begin(), pairs.end());
            std::vector<std::optional<Core>> holder(n);
            std::vector<bool> taken(cl.work.size(), false);
            for (const auto& [cst, i, k] : pairs) {
                if (!holder[i] && !taken[k]) {
                    holder[i] = cl.work[k];
                    taken[k] = true;
                }
            }
            for (const auto& c : holder) {
                L.holder.push_back(*c);
            }
        } else {
            L.holder = cl.work;
        }
    }
    // per bank: bytes and requests per K row; per physical NoC0 response link (bank -> holder, X then Y): the bytes and
    // which banks use it (shared: a bank whose responses share a link with another bank's)
    using PLink = std::pair<XY, XY>;
    std::map<PLink, std::set<int>> link_banks;
    std::map<PLink, int64_t> link_bytes;
    for (int64_t i = 0; i < n; ++i) {
        for (const auto& [b, t] : sl[i]) {
            L.row_bytes[b] += t * w_tb;
            L.row_reqs[b] += 1;
            for (const auto& l : cost::Geometry::path0(noc::EP_NOC0[b], phys(L.holder[i]))) {
                link_banks[l].insert(b);
                link_bytes[l] += t * w_tb;
            }
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        for (const auto& [b, t] : sl[i]) {
            (void)t;
            if (L.shared[b]) {
                continue;
            }
            for (const auto& l : cost::Geometry::path0(noc::EP_NOC0[b], phys(L.holder[i]))) {
                if (link_banks.at(l).size() > 1) {
                    L.shared[b] = true;
                    break;
                }
            }
        }
    }
    if (link_bytes.empty()) {
        throw std::invalid_argument("cost1d::layout: no response link");
    }
    for (const auto& [l, v] : link_bytes) {
        L.link_max = std::max(L.link_max, v);
    }
    L.rects_holder = n_rects(L.holder);
    std::vector<Core> others;
    for (const auto& c : L.holder) {
        if (c != L.snd) {
            others.push_back(c);
        }
    }
    L.rects_others = n_rects(others);
    return L;
}

std::shared_ptr<const std::optional<Layout>> layout_ptr(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    static Memo<LayKey, std::optional<Layout>> memo;
    const int oyr = sdoy_enabled() ? geo.oy : 0;  // HANG1-1
    return memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb, segs, place, corner, oyr),
                    [&] { return layout_impl(geo, Nt, pcn, w_tb, segs, place, corner, oyr); });
}

const Layout& need_layout(const std::shared_ptr<const std::optional<Layout>>& p) {
    if (!p->has_value()) {
        throw std::invalid_argument("cost1d: the configuration's placement does not fit");
    }
    return **p;
}

// Python-era debug hooks fixed at their defaults (the C++ op does not read them; _debug.py refuses them, DESIGN §2.19):
bool out_wflush() { return true; }               // OUT_WFLUSH_DEFAULT "1" (debug hook 1D_WFLUSH unset)
bool out_noc1(bool dout) { return dout; }        // debug hook 1D_WNOC unset: NoC1 for a DRAM output (CLK, DESIGN §2.18)

// FIT-3 (DESIGN.md 2.48): three mechanisms of the 1D kernel span that the price did not have, read from sub84's zones
// in each core's own clock (288011; BSM: per-tile wall clocks are offset by position, so cross-core raw stamps carry
// up to ~1 k cycles of offset). Debug hook 1D_FIT3 (_debug.py): "0" prices without them (A / B only); default on.
// (1) PRE_1D_CYC: the in1 reader's preamble, kernel start -> its first request (mm2d_in1_sender_writer.cpp, BRISC):
//     COUNTED (class K) from the mock-device JIT ELF (sub84-shaped il read, pcn 4 ibw 8): after wait_for_go, 25 16 B
//     lines run cold (the arg-table init, the args, the accessor, cb_reserve_back, the first column's address, the
//     read's command-buffer poll and register writes; Blackhole: instruction prefetcher off, I$ invalidated at launch,
//     a line from L1 >= 8 cycles, ISA InstructionCache.md) + one NOC_CMD_CTRL poll (a NoC register load >= 7 cycles):
//     25 x 8 + 7 = 207. Stamped: 148 + 50 (kernel start -> I1_RSV -> end, two zones of ~20 each) + the 10 lines after
//     the reserve: ~240. The strip branch shares the prologue up to the read loop.
// (2) the last-served reader on a binding response link (resp_link_priced, where that link, not the channel term, is
//     the block's shared bound): every reader's block crosses the same
//     link, which the other readers keep busy across block boundaries, so the reader whose responses that link serves
//     last cannot overlap its next block's issue with the link: its block k + 1 is in the link's queue only its re-issue
//     (barrier -> push -> reserve -> first request: IL_ISS0) and the request's one-way trip after its block k landed.
//     Block 0 (all readers issue together): the first response and barrier (L_RD_IN1) + the link's block; later blocks:
//     the link's block + the re-issue. 288011 (pcn 4 ibw 8, own clocks): the slow half of the readers lands every
//     2.24-2.26 k, the fast half 2.08-2.09 k; priced 2.02 k + 249 = 2.27 k (was 2.15 k for every reader).
// (3) the writer's tail is serial (amm_out_r1.h): the last subblock's posted writes, each holding the write command
//     buffer while its packet streams out (C_ISS_FLOOR + its flits: 65 cycles a 2 KB page; stamped 72-77, 288412),
//     then the fence round from cold (FIT-1's once-per-program round, noc::fence_early_round_cyc: fence-early's closing
//     issue() over the last subblock's banks, flush-first's finish() over every bank written) and the last fence read's
//     round trip (noc::fence_cyc(0)); where the doors' write pace binds, the door's last write + that read's service and
//     return (the round trip less the request's one-way trip). The price took the larger of the writes and the fence
//     round trip. sub84 (4 pages, 4 banks): 292 + 210 + 455 = 957 against ~965 stamped (288412 fence-early less its
//     zones) and 775 before.
bool fit3_enabled() { return debug::get_or("1D_FIT3", "1") != "0"; }
// FIT6 (DESIGN.md 2.48 FIT6): the dedicated in0 sender's pages wait at the doors behind the strip reads. Its RISCV_0
// reads the activation through the MRISC (NoC0) doors, the doors the slices' DRAM weight strips use, and a door serves
// its requests in arrival order. The strip readers keep a block of requests at their doors (each re-issues as soon as
// its block lands), so a dedicated-sender block lands one strip block later than its own read: max(its issue, its
// read) + the busiest door's strip block at the channel (rd1ch), which covers the latency. Measured in own clocks
// (Galaxy 295798 zones, q27_qkvg_p128 prep): block 0 issued over 0.2-6.4 k cycles, landed at 11.6 k, the strip block
// window 5.0-5.6 k; each later block 10.1-11.1 k cycles from its issue start. An L1 weight sends no strip request to a
// DRAM door (no wait). Debug hook 1D_DEDPUB=0: the block lands at its own read (the price before FIT6; A / B only)
bool dedq_enabled() { return debug::get_or("1D_DEDPUB", "1") != "0"; }
// TINY13 (DESIGN.md 2.97 TINY13): the tt in0 sender's period per K block, from its zones (Galaxy 298366, z_patch.py on
// the JIT kernels; 8-row 1D at Mt 5-16 and a 32-row cell). Per block the sender reserves its slot, issues its Mt x ibw
// pages, waits for the last response (barrier), checks the receivers' credits and multicasts. The in1 block of the same
// K block is issued with it (the il readers' issue starts 0.1-0.2 k cycles after the sender's in every sender-bound
// cell), so the in0 pages are served at the doors among the in1 block's reads.
// - The page issue by page bytes: the issue zone (first page to the last page's issue) over 512 B pages is 40-51 cycles
//   per page (9 cells, 10-128 pages per block; each cell steady to +-1 %), over 2 KiB pages 58.6 (z128t32, 16 pages);
//   the least-squares line through the origin in pages: C_I0TT_PG + C_I0TT_B x page bytes (43.9 at 512 B, 58.6 at
//   2 KiB). (W7b's 36 per 2 KiB page: the reader without the weight stream.) Debug hook 1D_I0ISS=0: noc::C_ISS in0_tt
//   36 (A / B only).
// - Per block besides the pages (the slot reserve, barrier end -> credit check, the credit check): C_I0_BLK, on both
//   in0 senders (i0blk_cyc).
// - The barrier's tail: i0door_mode.
// TINY14 (DESIGN.md 2.97 TINY14): the page issue does not depend on the page's bytes. Galaxy 298541 zones on 2 KiB pages
// (32-row bf16 in0, tt sender forced): notra_m128_k4096 pcn 1 ibw 32 (128 pages per block) 5669-5685 cycles = 44.4 per
// page, il_q27_inproj_m128 pcn 2 ibw 16 (64 pages) 2837-2857 = 44.5, every block to +-0.4 %; the 512 B cells 40.1-50.5
// (median 44). TINY13's 58.6 (z128t32, 16 pages per block, one cell) was the line's only 2 KiB point. C_I0TT_PG: the
// compiled loop (TensorAccessor page -> bank / offset, the read command) per page at any page size: 44.4. The line
// (hook 1D_I0ISS=line) priced notra_m128_k4096 p1i32 at 1.185 of its measured time (45.18 / 38.13 us), the flat issue
// at its zones' rate. Debug hook 1D_I0ISS=0: noc::C_ISS in0_tt 36 (A / B only)
constexpr double C_I0TT_PG = 44.4, C_I0TT_L0 = 38.975, C_I0TT_B = 0.0095640;
// TINY15 (DESIGN.md 2.97 TINY15): HELD (default 0, the head's in0_tt 36): with PK (DESIGN.md 2.103) the 8-row tt 1D it
// was measured for is no longer picked (grid 2007: no pick moves either way), and the only picks it moves are 32-row
// 2 KiB tt / amm sender ties that are unmeasured or contradicted where it matters (QB2 il_q27_inproj_m128 prep tt -> amm:
// QB2 289411 measured tt 4.8 % faster; fabric on, sub84 / sub86o m32 tt -> amm). Hook 1D_I0ISS=1|line: TINY14's flat
// 44.4 / TINY13's line (A / B)
bool i0iss_enabled() { return debug::get_or("1D_I0ISS", "0") != "0"; }
// TINY14 (DESIGN.md 2.97 TINY14): the in0 sender's per-block steps net of the profiler's own cost. The zones read 50
// (I0S_RSV) + 32 (I0S_BAR end -> I0S_SEM start) + 45 (I0S_SEM at ready receivers) = 128 cycles per block (TINY13), but a
// zone around a statement that does not wait reads 38-43 cycles (288194, §2.97 BANDS zone probe: the zone's own cost),
// and the 32-cycle gap between two zones with no statement between them is the zones' own code. Net: the slot reserve
// 50 - 40 = 10, the credit check 45 - 40 = 5, the gap 0: C_I0_BLK = 15. The amm sender (mm2d_in0_sender.cpp) runs the
// same steps (cb_reserve_back: DataflowBuffer::reserve_back is cb_reserve_back on Blackhole; the credit check
// noc_semaphore_wait): z64t32 (Galaxy 298366, 32-row M64 K4096 N2048 pcn 1 ibw 8 amm) reads I0_READ end -> I0_RECV
// start 31-41 (median 34), I0_RECV 44 at ready receivers (block 0): the same 15 net. Both senders pay it on their
// landing chain (R0), so an amm / tt tie stays a tie where the chain does not bind. Debug hook 1D_I0BLK=N: N cycles
// (0: none; A / B only)
constexpr double C_I0_BLK = 15.0;
double i0blk_cyc() {
    static const std::string d = "15";
    const std::string v = debug::get_or("1D_I0BLK", d);
    return v == d ? C_I0_BLK : std::atof(v.c_str());
}
// TINY13: the tt sender's block lands no earlier than its share of the busiest door's il block. A door serves the
// requests queued at it in turns across the requesting cores, so in0's p pages at a door are served over the first p
// rounds of the il readers' q reads per door per block: the last lands after min(1, p / q) of the door's block (p / q =
// Mt ibw / the widest reader's reads per block, both spread over the 8 banks). Zones: landed (from the issue start)
// 4.3-5.0 k cycles at zr3 (M 40 pcn 2: p / q 1.25, the il block 4.2 k + L0 0.4 k; barrier 2.9 k), 8.2-8.8 k at z40n8,
// 2.7 k at z40b, 3.4-3.6 k at z64c (issue 2.6 k + L0: issue-bound). At M 32 on 32-row tiles (5 pages, 15 reads, p / q
// 1 / 3) the sender keeps its slack (551: il_q27_inproj_m32 priced 0.92-0.96 of measured either way). The power job's
// 34 8-row 1D configurations at their telemetry clock (Galaxy 297924): price / measured median 0.928 -> 1.013 with this
// note's three terms. Debug hook 1D_I0DOOR=0: off (A / B only)
// TINY14: debug hook 1D_I0DOOR=2: the share by the door's rounds (the sender's pages at the busiest door, cdiv(p, 8),
// over one reader's reads at a door, ibw x cdiv(pcn, 8): each core's columns in their own bank when Nt % 8 == 0,
// TINY10's d) instead of p / q (A / B only)
// TINY15 / TINY16 (DESIGN.md 2.97 TINY16): the door share on PK's (amm) sender too (its read lands behind its share of the
// il block at the doors, 298736 zones: the read barrier waits 0.3-2.2 k cycles at two K blocks), and PK candidates
// bounded by IL_D_TINY as the th-row 1D (deep il blocks, d 16: the receivers' start-up spread). Default on; debug
// hooks PK_DOOR=0 / PK_D8=0: off (A / B only)
bool pk_door() { return debug::get_or("PK_DOOR", "1") != "0"; }
bool pk_d8() { return debug::get_or("PK_D8", "1") != "0"; }
int i0door_mode() {
    const std::string v = debug::get_or("1D_I0DOOR", "1");
    return v == "0" ? 0 : (v == "2" ? 2 : 1);
}
// FIT4 (DESIGN.md 2.48, FIT2-4): transpose_a's pass before the in1 wait (simulate's t_mm). HELD: debug hook 1D_TRAOV=1
// opts in (A / B only). It moves QB2 tra_m32 prep pcn 2 ibw 8 1 x 2 -> pcn 1 ibw 16 1 x 1, measured a tie over the dies
// (291729: d0 +0.01 %, d1 +0.31 %, d2 -0.15 %, d3 -0.19 %) and it prices pcn 1 5 % under its measured time: pcn 1's
// late readers (the door's per-reader service order, PLN-4 / PLN3-1) are not priced yet, so the term lands with them
bool traov_enabled() { return debug::get_or("1D_TRAOV", "0") == "1"; }

// FIT2c (DESIGN.md 2.48): the 1D TDP activity of every plan at its FPU duty (clk::duty_k, the il table). Debug hook 1D_DUTY
// (_debug.py): "0" prices the form before FIT2c, il at its duty and every other plan at full activity x power_ratio
// (PR_LOFI_1x1, FITTED: MEAS_cp s2's LoFi 1 x 1 ratio, bf8 0.75 / bf4 0.91); A / B only.
bool duty1d_enabled() { return debug::get_or("1D_DUTY", "1") != "0"; }
double power_ratio(const std::string& dtype, const std::string& fid, int64_t sh, int64_t sw) {
    if (sh * sw == 1 && fid == "LoFi") {
        return dtype == "bf8" ? 0.75 : (dtype == "bf4" ? 0.91 : 1.0);
    }
    return 1.0;
}
// NAT25 (DESIGN.md 2.99.4, cost2d::out_wreq_busy): a DRAM output's write requests' TDP activity: tiled one a tile page,
// row-major one a datum row per core's column block (cost2d::rm_runs under the column map). PK (DESIGN.md 2.103; merge
// TINY16): the writer's th-row pages, pk_mt x Nt, two writes each at th 8 (out_writer)
double out_wreq_busy_1d(int64_t Mt, int64_t Nt, int64_t pcn, const Cfg& cfg) {
    const double reqs = cfg.rm ? double(Mt * 32) * double((Nt + pcn - 1) / std::max<int64_t>(1, pcn)) *
                                     double(cost2d::rm_runs(pcn, cfg.rm_wb))
                      : cfg.pk ? double(int64_t(cfg.pk_mt) * Nt * (cfg.pk == 4 ? 2 : 1))
                               : double(Mt * Nt);
    return clk::k_wreq() * reqs;
}

// busy core-cycles of n cores at per_core cycles each with d16 MVMUL cycles per core (c2::mv_pair_cycles per pair: 16 x phases, 8 x phases at th 8 / 16); CAL2
// (DESIGN §2.72): x clk::in0_k of the activation's format (atb: its bytes per 32-row page)
// TINY4 (DESIGN.md 2.78 (b)): th < 32: the th-row pair's measured power per busy cycle (clk::duty_k_th, by duty and
// subblock class)
double busy_1d(const std::string& dtype, const std::string& fid, bool il, int64_t sh, int64_t sw, int64_t n, double per_core,
               double d16, double atb, uint32_t th) {
    const double k0 = clk::in0_k(atb / 1024.0);
    if (il || duty1d_enabled()) {
        return double(n) * per_core * clk::duty_k_th(dtype, fid, d16 / per_core, th, clk::sub_class(sh, sw), true) * k0;
    }
    return double(n) * per_core * power_ratio(dtype, fid, sh, sw) * k0;
}
constexpr double PRE_1D_LINES = 25.0, L1_LINE_CYC = 8.0, NOC_REG_POLL_CYC = 7.0;
double pre_1d_cyc() { return fit3_enabled() ? PRE_1D_LINES * L1_LINE_CYC + NOC_REG_POLL_CYC : 0.0; }
// a posted page's issue on the writer's chain: the issue floor + the packet's flits (the command buffer takes the next
// write when the previous packet has left)
double posted_page_cyc(double page_bytes) { return noc::C_ISS_FLOOR + noc::wr_flits(page_bytes); }

// FIT-3b (DESIGN.md 2.48): the 1D call's period from its parts instead of OVH_A + OVH_B x cores (cost2d::period's lump):
// T = max(the traced launch floor, span + T_LAUNCH_1D), in the model-like context FLR / TRC price (a trace replays the
// program many times; the replay boundary E, reset wait + the first program's dispatch with binaries, is the timing
// protocol's and is the scorer's term: dispatch::Terms::replay10, reported, subtracted from the measured sustained time
// by the accuracy tooling for every mode). Debug hook 1D_OVH (_debug.py): "1" the lump as before (A / B only).
// - T_LAUNCH_1D_CYC: the in-replay launch gap of a 1D program, last core's end -> the next call's kernels start, in each
//   core's own clock: BSM's N14 stamps on 1D programs (qb2-120-p11t03 d0, fp_model/bsm/design_218.md line 54,
//   own1d.py), L1 output 0.78-0.86 us at 1.35 GHz; the midpoint 0.82 us = 1107 cycles (class H, stamped). Stamped on a
//   pre-fence tree (acked output writes; their DRAM-output 1.17-1.20 us included the closing write barrier, now FIT3's
//   fence in the span): re-stamp on current kernels (open, DESIGN 2.48 FIT-3b). sub84 (290056): the in-replay period P
//   16.627 us less FIT3's priced span 15.834 = 0.79 us.
// - Per-tile clock offsets are not a part (they distorted only the raw-stamp reading of the gap); no per-core term (the
//   gap is flat over 20-110 cores, BSM).
bool fit3b_enabled() { return debug::get_or("1D_OVH", "") != "1"; }
constexpr double T_LAUNCH_1D_CYC = 1107.0;
double period1d(double span, uint32_t cores, double f) {
    if (!fit3b_enabled()) {
        return cost2d::period(span, cores, f);
    }
    return std::max(cost2d::launch_floor(cores, f), span + T_LAUNCH_1D_CYC / (f * 1e3));
}

}  // namespace

// ------------------------------------------------------------------------------------------------------- geometry
std::string place_name(Place p) { return p == Place::Rows ? "rows" : (p == Place::Near ? "near" : "blind"); }

XY Geo::phys(const Core& c) const {
    const auto px = phys_cols(*this);
    return {px[c.first], int(c.second) + 2 + oy};
}

std::optional<Layout> layout(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                             bool corner) {
    return *layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner);
}

std::pair<int64_t, int64_t> layout_rects(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                                         bool corner) {
    const auto p = layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner);
    if (!p->has_value()) {
        throw std::invalid_argument("cost1d: the placement does not fit");
    }
    return {(*p)->rects_holder, (*p)->rects_others};
}

std::pair<uint32_t, uint32_t> bbox(int64_t n, std::pair<uint32_t, uint32_t> grid) {
    const int64_t gx = std::min<int64_t>(n, grid.first);
    return {uint32_t(gx), uint32_t(cdiv(n, gx))};
}

CoreLayout core_layout(int64_t n, std::pair<uint32_t, uint32_t> grid, bool corner) {
    const auto [gx, gy] = bbox(n, grid);
    std::vector<Core> box;
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < gx; ++x) {
            box.emplace_back(x, y);
        }
    }
    CoreLayout r;
    r.gx = gx;
    r.gy = gy;
    if (corner) {
        r.work.assign(box.end() - n, box.end());
        r.snd = r.work.back();
    } else {
        r.work.assign(box.begin(), box.begin() + n);
        r.snd = r.work.front();
    }
    return r;
}

int64_t span_hops(int64_t gx, int64_t gy) {
    const auto cols = translated_cols(int(gx));
    return cols[gx - 1] - cols[0] + gy - 1;
}

Segs weight_segments(const WeightLayout& w) {
    std::vector<Strip> s = w.strips;
    std::stable_sort(s.begin(), s.end(), [](const Strip& a, const Strip& b) { return a.c0 < b.c0; });
    Segs out;
    for (const auto& x : s) {
        if (x.w) {
            out.push_back({int64_t(x.c0), int64_t(x.w), int64_t(x.bank)});
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------- prices
// log-linear interpolation of a (request bytes, value) table (CH_MED, REQ_EFF), clamped at both ends
double ch_blind(double req_bytes, const std::vector<std::pair<double, double>>& pts) {
    if (req_bytes <= pts[0].first) {
        return pts[0].second;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto [s0, r0] = pts[i];
        const auto [s1, r1] = pts[i + 1];
        if (req_bytes <= s1) {
            const double u = std::log(req_bytes / s0) / std::log(s1 / s0);
            return r0 + (r1 - r0) * u;
        }
    }
    return pts.back().second;
}

// cycles one request of nbytes holds the channel beyond its bytes: nbytes / chb x (1 / eff - 1), eff = REQ_EFF by size
// (a GDDR-side time: at a lower AICLK chb is larger and the cycles fewer). DESIGN §2.18 N14
double req_occ(double nbytes, double chb) {
    if (nbytes >= REQ_EFF().back().first) {
        return 0.0;
    }
    const double e = ch_blind(nbytes, REQ_EFF());
    return nbytes / chb * (1.0 / e - 1.0);
}

// in0 L1 page issue cycles: tt-metal's TensorAccessor loop (C_PG_L1_TT 44.7, a divide per page over 110 L1 banks) or
// the amm sender's counter walk (C_PG_L1 34). Measured: N14 stamps (lmh_odd M=256 L1 tt), DESIGN §2.18 N14
double in0_l1_page_cyc(const Cfg& cfg) { return !cfg.in0_amm ? C_PG_L1_TT : C::C_PG_L1; }

// in0 DRAM page issue cycles: the sender's compiled loop (noc::C_ISS in0_amm 34; N11, DESIGN §2.18; MEAS_dm s4's 70 was
// a probe loop with two runtime divides, not the sender's). TINY13 (DESIGN.md 2.97): the tt sender's per page by the
// page's bytes, in0_tt_page_cyc
double in0_tt_page_cyc(double page_bytes) {
    if (!i0iss_enabled()) {
        return noc::c_iss("in0_tt");
    }
    return debug::get_or("1D_I0ISS", "0") == "line" ? C_I0TT_L0 + C_I0TT_B * page_bytes : C_I0TT_PG;
}
// PK (DESIGN.md 2.103): the amm sender's stacked th-row pages, per block and per page (MEASURED: Galaxy 298531)
constexpr double PK_ISS_BLK = 140.0, PK_ISS_PG = 36.0;
double in0_page_cyc(const Cfg& cfg) {
    // PK (DESIGN.md 2.103): the amm sender's stacked th-row page issue, measured (Galaxy 298531, I0_ISS zones over 11
    // PK cells: 140 + 36 cycles per 512 B page; noc::C_ISS_FLOOR + the stacked destination's per-page arithmetic)
    if (cfg.pk) {
        return PK_ISS_PG;
    }
    return !cfg.in0_amm ? in0_tt_page_cyc(double(cfg.atbv())) : noc::c_iss("in0_amm");
}

namespace {
// PK (DESIGN.md 2.103): the in0 sender's pages a block (Mt x ibw, or the th-row pages pk_mt x ibw), a page's bytes,
// the rows of its page map (in0_bank_balance), and the multicast's bytes a block (the CB's 32-row tiles, the stacked
// layout's rows past the tensor included)
int64_t in0_rows(const Cfg& c, int64_t Mt) { return c.pk ? int64_t(c.pk_mt) : Mt; }
// the sender's issue per block: C_ISS0_BLK + pages x C_ISS0_PG (PK: PK_ISS_BLK + pages x PK_ISS_PG, measured)
double in0_iss_cyc(const Cfg& c, int64_t pages, double k0) {
    if (c.pk) {
        return PK_ISS_BLK + double(pages) * rd1_iss(k0, PK_ISS_PG) * PK_ISS_PG;
    }
    return C::C_ISS0_BLK + double(pages) * rd1_iss(k0, C::C_ISS0_PG()) * C::C_ISS0_PG();
}
int64_t in0_pages(const Cfg& c, int64_t Mt, int64_t ibw) { return in0_rows(c, Mt) * ibw; }
int64_t in0_pb(const Cfg& c) { return c.pk ? int64_t(c.pk_pb) : int64_t(c.atbv()); }
int64_t in0_mc_bytes(const Cfg& c, int64_t Mt, int64_t ibw) { return Mt * ibw * int64_t(c.atbv()); }
// the output's bytes (the tensor's: th-row pages under PK)
double out_bytes(const Cfg& c, int64_t Mt, int64_t Nt) {
    return c.pk ? double(int64_t(c.pk_mt) * Nt * int64_t(c.pk_ob)) : double(Mt * Nt * 2048) * c.osc();
}
}  // namespace

// The strip read's shape per K block: link = the busiest core's bytes, nreq_max = its requests, occ = the busiest
// bank's bytes, rsz = the byte-weighted mean request size. An interleaved weight is read one tile per request, its
// banks loaded evenly (occ = block bytes x n / 8: tt-metal's interleaved page map, DRM-16)
bool trb8_weight(const WeightLayout& w) {
    // BLK (DESIGN.md 2.46): see cost1d.hpp
    // (NAT6: not on a DRAM-sharded weight read tile by tile: its pages are not interleaved, WeightLayout::dsh)
    return w.il && w.trb && w.tr_tiles() && w.l1_banks == 0 && w.batch == 1 && w.tb % 64 == 0 && !w.dsh &&
           debug::get_or("1D_TRB8", "") != "0";
}
// DOOR5 (DESIGN.md 2.94): a deep il block issued whole backs the request paths up past the routers' shared-buffer
// threshold (NOC_LOW, 48 of a link's 64 flit credits), where every VC of the link sends only with all its credits back:
// the door's input and its responses starve. Offline flit simulation (scratchpad/door5/t dsim, ttsim's RTL rules): p1i32
// (32 reads per reader per bank) reads 116 k cycles against 99 k with the rule off or with at most 16 reads in flight;
// 16 in flight still covers the door (8 readers x 16 per door against DOOR_RD 8 + a round trip). Galaxy 297357
// (DESIGN 2.94): at 16, 0.982-0.989 on the deepest blocks but 1.009 on p2i16 K8192 and no pick moved, so it is not the
// default (a kernel change must not be slower anywhere): off (0, the head's whole-block issue) unless the hook sets it.
// The deep blocks' remaining loss is the start-up starvation (TINY9), not this. Debug hook 1D_ILCAP (_debug.py): N
uint32_t il_cap() {
    const std::string v = debug::get_or("1D_ILCAP", "0");
    return static_cast<uint32_t>(std::stoul(v));
}
uint32_t trb8_q(bool weight_ok, uint32_t ibw, uint32_t sw, uint32_t tb) {
    return weight_ok && ibw % 8 == 0 && sw == 1 && (ibw / 8) * tb <= 16384 ? ibw / 8 : 0;
}

// PLAN1 (planning time): the strips in column order without overlap (as the live strips are built), so the strips a
// column window [n0, n1) overlaps are a contiguous run, found by a sweep instead of a scan of every strip per window
// (the same strips in the same order: the same sums). Any other list takes the full scan.
namespace {
bool segs_sorted(const Segs& segs) {
    for (size_t i = 1; i < segs.size(); ++i) {
        if (segs[i][0] < segs[i - 1][0] + segs[i - 1][1] || segs[i - 1][1] <= 0) {
            return false;
        }
    }
    return segs.empty() || segs.back()[1] > 0;
}
}  // namespace

In1Shape in1_shape(int64_t pcn, int64_t n, int64_t Nt, int64_t ibw, int64_t w_tb, const Segs& segs, bool interleaved,
                   const Cfg* il_cfg) {
    In1Shape r;
    if (interleaved) {
        const int64_t b = ibw * pcn * w_tb;
        r.link = b;
        r.nreq_max = ibw * pcn;
        r.occ = double(b * n) / 8.0;
        r.rsz = double(w_tb);
        if (il_cfg && il_cfg->il && il_cfg->trb) {
            // NAT: every slice reads the same K block at once: the busiest bank's bytes per block from the page map
            // ([N, K]: page n Kt + k puts a K block of ibw < 8 rows into ibw banks when Kt % 8 == 0). Row-major [K, N]
            // (page k Nt + n) spreads a block within a tile per bank and row: the even spread above, as before (the
            // exact count moved the 62080-column head's pick from 97 to 47 cores at a 0.1 % price difference, 5 %
            // slower measured: DESIGN NAT-12)
            std::array<int64_t, 8> cnt{};
            for (int64_t c = 0; c < Nt; ++c) {
                for (int64_t k = 0; k < ibw; ++k) {
                    cnt[(il_cfg->trb ? c * int64_t(il_cfg->kt) + k : k * Nt + c) % 8] += 1;
                }
            }
            r.occ = double(*std::max_element(cnt.begin(), cnt.end()) * w_tb);
            if (il_cfg->trb8) {  // BLK (DESIGN.md 2.46): 8 reads of q tiles per column and block, same bank loads
                r.rsz = double(int64_t(il_cfg->trb8) * w_tb);
                r.nreq_max = 8 * pcn;
            }
        }
        return r;
    }
    std::array<double, 8> occ{};
    int64_t link = 0, nreq_max = 0;
    double rb = 0.0, rw = 0.0;
    const bool sorted = segs_sorted(segs);
    size_t first = 0;  // (sorted: the first strip ending after the window's start; windows ascend)
    for (int64_t x = 0; x < n; ++x) {
        const int64_t n0 = x * pcn, n1 = std::min(Nt, (x + 1) * pcn);
        int64_t nreq = 0, b = 0;
        size_t i0 = 0, i1 = segs.size();
        if (sorted) {
            while (first < segs.size() && segs[first][0] + segs[first][1] <= n0) {
                ++first;
            }
            i0 = first;
        }
        for (size_t i = i0; i < i1; ++i) {
            const auto& [c0, w, bank] = segs[i];
            if (sorted && c0 >= n1) {
                break;
            }
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
            if (lo < hi) {
                const int64_t sz = (hi - lo) * w_tb;
                occ[bank] += double(ibw * sz);
                nreq += ibw;
                b += ibw * sz;
                rb += double(ibw * sz * sz);
                rw += double(ibw * sz);
            }
        }
        link = std::max(link, b);
        nreq_max = std::max(nreq_max, nreq);
    }
    r.link = link;
    r.nreq_max = nreq_max;
    r.occ = occ[0];
    for (double v : occ) {
        if (v > r.occ) {
            r.occ = v;
        }
    }
    r.rsz = rb / std::max(rw, 1.0);
    return r;
}

// The strip block's channel time (us): per bank, its bytes at the GDDR channel's rate chb (noc::ch_bclk: CH_GBPS / f)
// plus each request's req_occ, times the door factor of door_kresp (N14: K_RESP = 2 responses per door, coupled doors
// share links; not in the lower bound), plus the activation's DRAM pages on the same channel (act_b); the busiest bank
// binds. Bounded below by the busiest physical NoC0 link at LINK_B. DESIGN §2.5 "Superseded (N14)", §2.18 N14 / N15
std::array<bool, 8> straddled_banks(int64_t Nt, int64_t pcn, const Segs& segs) {
    std::array<bool, 8> any{}, pure{};
    const bool sorted = segs_sorted(segs);  // (PLAN1: the sweep of in1_shape)
    size_t first = 0;
    for (int64_t n0 = 0; n0 < Nt; n0 += pcn) {
        const int64_t n1 = std::min(Nt, n0 + pcn);
        std::array<bool, 8> mine{};
        int nb = 0;
        size_t i0 = 0;
        if (sorted) {
            while (first < segs.size() && segs[first][0] + segs[first][1] <= n0) {
                ++first;
            }
            i0 = first;
        }
        for (size_t i = i0; i < segs.size(); ++i) {
            const auto& [c0, w, bank] = segs[i];
            if (sorted && c0 >= n1) {
                break;
            }
            if (std::max(n0, c0) < std::min(n1, c0 + w) && !mine[size_t(bank)]) {
                mine[size_t(bank)] = true;
                ++nb;
            }
        }
        for (size_t b = 0; b < 8; ++b) {
            if (mine[b]) {
                any[b] = true;
                pure[b] = pure[b] || nb == 1;
            }
        }
    }
    std::array<bool, 8> out{};
    for (size_t b = 0; b < 8; ++b) {
        out[b] = any[b] && !pure[b];
    }
    return out;
}

double ch_time_us(const Cfg& cfg, int64_t ibw, int64_t w_tb, const Segs& segs, double req_bytes, double occ, double f,
                  double act_b, bool lb, double* strad) {
    const double fk = f * 1e3;
    if (strad) {
        *strad = 0.0;
    }
    if (cfg.subdev && cfg.w_interleaved && cfg.geo && req_bytes > 0.0 && debug::get_or("1D_SDDOOR", "") == "1") {
        // FIT-3 (DESIGN.md 2.48): a sub-device's interleaved read through the door model (as the 2D strip's
        // in1_door_us): the busiest bank's reads at noc::door_read_cycles (the channel behind the column FIFO's
        // head-of-line with all four doors of each column busy, the per-request floor, the flits), its activation
        // pages at the channel rate, instead of CH_MED (FITTED). Debug hook 1D_SDDOOR (_debug.py): "1" opts in
        // (A / B only; held until its pick moves are measured: Galaxy sub84 / sub86o in place ibw 8 -> 16, QB2
        // sub86o in place and d1-d3 sub84 / sub86o in0 tt -> amm)
        const double chb = noc::ch_bclk(f);
        return (occ / req_bytes * noc::door_read_cycles(req_bytes, f, 4) + act_b / chb) / fk;
    }
    if (cfg.w_interleaved || !cfg.geo) {  // no geometry / interleaved: the busiest bank at CH_MED (FITTED, see above)
        return (occ + act_b) / (ch_blind(req_bytes, CH_MED()) * fk);
    }
    const auto lp = layout_ptr(*cfg.geo, cfg.Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner);
    const Layout& lay = need_layout(lp);
    const double chb = noc::ch_bclk(f);
    // PLN2 (DESIGN.md 2.54): the door factor between kresp_clock's grid points. door_kresp's door time T(g) (cycles) is
    // made non-increasing on the grid (§2.50); between grid points the factor of the grid point below, s(g_dn), scales
    // with the channel time at f, capped by T(g_up), the door's time at the grid point above (its schedule is feasible
    // at f < g_up). The door time in cycles is then non-increasing as f falls everywhere, not only on the grid:
    // rounding f to the nearest grid point applied the factor of g_dn to the channel time at f > g_dn, a saw of up to
    // +7 % in cycles at each half step as the clock fell (sub84 prep forced pcn 3 ibw 8 near: 17102 -> 16741 -> 16381
    // -> 16020 -> 16993 cycles at 1.075 / 1.05 / 1.025 / 1.0 / 0.975 GHz). Held at first (Galaxy tra_m32 prep pcn 1 ->
    // pcn 2 1x2 measured +1.3 %, 290746: the 75 W clock solve's error, gone with FIT2c's duty form); landed by PLN3
    // (DESIGN.md 2.61): on the head its two moves measure faster. Debug hook 1D_KGRID=0: the nearest grid point's
    // factor, as before (A / B only)
    const bool kgrid = debug::get_or("1D_KGRID", "1") != "0";
    std::vector<std::pair<int, double>> slow_dn, slow_up;
    const double g_up = kresp_grid(f, true), chb_up = noc::ch_bclk(g_up);
    if (!lb) {
        slow_dn = door_kresp(*cfg.geo, cfg.Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner,
                             kgrid ? kresp_grid(f, false) : kresp_clock(f));
        if (kgrid) {
            slow_up = door_kresp(*cfg.geo, cfg.Nt, cfg.pcn, w_tb, segs, cfg.place, cfg.corner, g_up);
        }
    }
    const auto factor = [](const std::vector<std::pair<int, double>>& sl, int b) {
        double s = 1.0;
        for (const auto& [bk, v] : sl) {
            if (bk == b) {
                s = v;
            }
        }
        return s;
    };
    bool any = false;
    double ch = 0.0;
    const std::array<bool, 8> sb = strad ? straddled_banks(cfg.Nt, cfg.pcn, segs) : std::array<bool, 8>{};
    for (int b = 0; b < 8; ++b) {
        const int64_t rb = lay.row_bytes[b], rq = lay.row_reqs[b];
        if (!rb) {
            continue;
        }
        const auto row = [&](double cb) {
            return double(ibw) * (double(rb) / cb + double(rq) * req_occ(double(rb) / double(rq), cb));
        };
        const double door =
            kgrid ? std::min(factor(slow_dn, b) * row(chb), factor(slow_up, b) * row(chb_up))
                  : factor(slow_dn, b) * double(ibw) *
                        (double(rb) / chb + double(rq) * req_occ(double(rb) / double(rq), chb));
        const double v = door + act_b / chb + act_b / cfg.atbv() * req_occ(cfg.atbv(), chb);
        if (strad && sb[size_t(b)]) {
            *strad = std::max(*strad, v / fk);
        }
        if (!any || v > ch) {
            ch = v;
            any = true;
        }
    }
    ch /= fk;
    return std::max(ch, double(ibw * lay.link_max) / (C::LINK_B_CLK * fk));
}

// NAT-4: an L1 weight read tile by tile: page p (k Nt + c, or c Kt + k for [N, K]) is served by L1 bank p % l1b, one
// target service (noc::T_SVC_L1) plus the response's flits per request; every slice reads the same K block at once.
// -> the busiest bank's serving time per block (us)
double l1_serve_us(const Cfg& cfg, int64_t Nt, int64_t ibw, int64_t w_tb, double f) {
    std::vector<int64_t> cnt(cfg.l1b, 0);
    const int64_t shr = cfg.l1shr, shc = cfg.l1shc;
    auto bank = [&](int64_t r, int64_t c, int64_t C) {  // (a sharded weight: shard (r / shr) ceil(C / shc) + c / shc)
        return (shr && shc) ? ((r / shr) * cdiv(C, shc) + c / shc) % int64_t(cfg.l1b) : (r * C + c) % int64_t(cfg.l1b);
    };
    for (int64_t c = 0; c < Nt; ++c) {
        for (int64_t k = 0; k < ibw; ++k) {
            cnt[cfg.trb ? bank(c, k, int64_t(cfg.kt)) : bank(k, c, Nt)] += 1;
        }
    }
    const double svc = double(noc::T_SVC_L1) + double(noc::flits(double(w_tb)));
    return double(*std::max_element(cnt.begin(), cnt.end())) * svc / (f * 1e3);
}

namespace {

// L1W: an L1 weight's responses on NoC0 (bank core -> slice core, east then south). Bytes per K row on the busiest
// link. Placement-blind: the page's bank core is taken uniformly over the grid's cores (the allocator shuffles the L1
// bank ids over the workers; the exact map is the allocator's and is not in WeightLayout); slice cores and physical
// positions from the 1D layout (blind placement: core_layout). The expectation over the bank map; tt-metal's shuffled
// map on the BH Galaxy grid puts 156 KB (vs 133 KB here) of a 32-row block on its busiest link at pcn 1.
// NAT-4 (sub-device): a DRAM weight read tile by tile into slices packed on a sub-device's rectangle: the same busiest
// NoC0 link per K row with the responses from the DRAM doors (noc::EP_NOC0 of bank (k Nt + c) % 8, the eight K-row
// phases averaged) instead of the L1 banks
bool il_noc1_enabled();
bool resp_link_priced(const Cfg& cfg) { return cfg.l1b || (cfg.subdev && cfg.w_interleaved); }

double l1_resp_link_row_bytes(const Cfg& cfg, int64_t Nt, int64_t w_tb) {
    if (!cfg.geo || !resp_link_priced(cfg)) {
        return 0.0;
    }
    // FIT2 (HRV2-1, DESIGN.md 2.48): a sub-device's interleaved read with ILNOC1 (mode1d_program.cpp's pair, kept whole on
    // a sub-device view since HRV2): every reader but the sender reads its cross bank on NoC1, so those responses leave
    // the NoC0 links for NoC1's (Y then X from the bank's NoC1 door)
    const bool xn1 = !cfg.l1b && il_noc1_enabled() && (!cfg.trb || cfg.trb8 != 0);
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, bool, bool, bool>;
    static Memo<K, double> memo;
    return *memo.get(std::forward_as_tuple(*cfg.geo, Nt, int64_t(cfg.pcn), w_tb, cfg.corner, bool(cfg.l1b), xn1), [&] {
        const Geo& g = *cfg.geo;
        const int64_t pcn = cfg.pcn, n = cdiv(Nt, pcn);
        const auto cl = core_layout(n, {uint32_t(g.gx), uint32_t(g.gy)}, cfg.corner);
        const auto px = phys_cols(g);
        std::vector<XY> src;
        for (int y = 0; y < g.gy; ++y) {
            for (int x = 0; x < g.gx; ++x) {
                src.push_back({px[x], y + 2 + g.oy});
            }
        }
        // NoC0 links by (x, y, dir): dir 0 east out of (x, y), 1 south out of (x, y)
        std::vector<double> load(size_t(noc::GX) * noc::GY * 2, 0.0);
        auto at = [&](int x, int y, int d) -> double& { return load[(size_t(y) * noc::GX + x) * 2 + d]; };
        auto add = [&](XY s, XY dst, double b) {
            int x = s.first, y = s.second;
            while (x != dst.first) {
                at(x, y, 0) += b;
                x = (x + 1) % noc::GX;
            }
            while (y != dst.second) {
                at(x, y, 1) += b;
                y = (y + 1) % noc::GY;
            }
        };
        // NoC1 links by (x, y, dir): dir 0 west out of (x, y), 1 north out of (x, y)
        std::vector<double> load1(size_t(noc::GX) * noc::GY * 2, 0.0);
        auto at1 = [&](int x, int y, int d) -> double& { return load1[(size_t(y) * noc::GX + x) * 2 + d]; };
        auto add1 = [&](XY s, XY dst, double b) {
            int x = s.first, y = s.second;
            while (y != dst.second) {
                at1(x, y, 1) += b;
                y = (y - 1 + noc::GY) % noc::GY;
            }
            while (x != dst.first) {
                at1(x, y, 0) += b;
                x = (x - 1 + noc::GX) % noc::GX;
            }
        };
        // ILNOC1's pair: the west and east banks whose NoC0 doors share a row (the legacy table: banks 0 and 4, row 11)
        int bw = -1, be = -1;
        for (int a = 0; a < 4 && xn1 && bw < 0; ++a) {
            for (int b = 4; b < 8; ++b) {
                if (noc::EP_NOC0[a].second == noc::EP_NOC0[b].second) {
                    bw = a;
                    be = b;
                    break;
                }
            }
        }
        // FIT (DESIGN.md 2.48 FIT-3): a tile's response occupies the link for its flits, header included (noc::flits:
        // 1088 B = 17 data flits + 1), not its bytes / 64; "bytes" below are flit-bytes (flits x FLIT)
        const double tile_b = double(noc::flits(double(w_tb)) * noc::FLIT);
        for (int64_t i = 0; i < n; ++i) {
            const XY dst{px[cl.work[i].first], int(cl.work[i].second) + 2 + g.oy};
            if (cfg.l1b) {
                const double row_b = double(std::min(Nt, (i + 1) * pcn) - i * pcn) * tile_b / double(src.size());
                for (const XY& s : src) {
                    add(s, dst, row_b);
                }
            } else {
                // the core's NoC1 bank (none for the sender): west cores (phys x < 9) the east bank, east cores the west
                const int xb = bw < 0 || cl.work[i] == cl.snd ? -1 : (dst.first < 9 ? be : bw);
                for (int64_t c = i * pcn; c < std::min(Nt, (i + 1) * pcn); ++c) {
                    for (int64_t k = 0; k < 8; ++k) {
                        const int b = int((k * Nt + c) % 8);
                        if (b == xb) {
                            add1(noc::EP_NOC1[size_t(b)], dst, tile_b / 8.0);
                        } else {
                            add(noc::EP_NOC0[size_t(b)], dst, tile_b / 8.0);
                        }
                    }
                }
            }
        }
        return std::max(*std::max_element(load.begin(), load.end()), *std::max_element(load1.begin(), load1.end()));
    });
}

// L1W: the busiest response link's time per K block (us) at LINK_B_CLK: a bound on the block's in1 read
double l1_resp_link_us(const Cfg& cfg, int64_t Nt, int64_t ibw, int64_t w_tb, double f) {
    return double(ibw) * l1_resp_link_row_bytes(cfg, Nt, w_tb) / (C::LINK_B_CLK * f * 1e3);
}

// L1W (N6, DESIGN 2.18): the block's L1 response flows over-subscribe that link while the slices issue their requests
// (its bytes take longer at LINK_B_CLK than the busiest slice's nreq requests take to issue). A tile that reads or
// serves a contended response flow lands its NoC1 traffic at about half its port (P5g: every slowed multicast lands
// at 26.6-30.8 B/clk; here LINK_B / 2): the in0 multicast into the box and the in0 pages into the sender, while any
// in1 block of the slices is in flight.
bool l1_land_contended(const Cfg& cfg, int64_t Nt, int64_t ibw, int64_t w_tb, int64_t nreq, double req_us, double f) {
    return resp_link_priced(cfg) && l1_resp_link_us(cfg, Nt, ibw, w_tb, f) > double(nreq) * req_us;
}

// L1W: the end of a NoC1 landing of `work` us (at its own rate) started at t0 that runs at `slow` (<= 1) of that rate
// inside the windows (sorted, disjoint: the in1 blocks of the slices)
double land_end(double t0, double work, double slow, const std::vector<std::pair<double, double>>& win) {
    double t = t0, w = work;
    for (const auto& [a, b] : win) {
        if (b <= t) {
            continue;
        }
        if (a > t) {
            if (t + w <= a) {
                return t + w;
            }
            w -= a - t;
            t = a;
        }
        if (t + w / slow <= b) {
            return t + w / slow;
        }
        w -= (b - t) * slow;
        t = b;
    }
    return t + w;
}

}  // namespace

// One strip block (us): core = max(busiest core's bytes / LINK_B (its response link), its requests x the request time,
// its issue chain (FIT2: C_ISS1_BLK + requests x C_ISS1_REQ, replacing RD1_GBPS)); ch = ch_time_us (or, for an L1 weight, the L1 banks' service
// and the busiest response link). The caller maxes core (+ L_RD_IN1) and ch: both bound the same block
std::tuple<double, double, int64_t> in1_block_us(
    const Cfg& cfg, int64_t pcn, int64_t n, int64_t Nt, int64_t ibw, int64_t w_tb, const Segs& segs, double f,
    double act_b, std::optional<double> req_us, bool lb, double* strad) {
    if (strad) {
        *strad = 0.0;
    }
    const double fk = f * 1e3;
    const auto s = in1_shape(pcn, n, Nt, ibw, w_tb, segs, cfg.w_interleaved, &cfg);
    if (cfg.l1b) {  // NAT-4: an L1 weight: no DRAM channel for it (the activation's DRAM pages still are), L1 banks
        const double req = req_us.value();  // (every caller passes the request time: cost2d in1_req_us or the bound's)
        const double core = std::max(double(s.link) / (C::LINK_B_CLK * fk), double(s.nreq_max) * req);
        const double ch = std::max({act_b ? act_b / (ch_blind(double(w_tb), CH_MED()) * fk) : 0.0,
                                    l1_serve_us(cfg, Nt, ibw, w_tb, f), l1_resp_link_us(cfg, Nt, ibw, w_tb, f)});
        return {core, ch, s.nreq_max};
    }
    const double per = double(s.link) / (C::RD1_GBPS * 1e3);  // (FITTED, see C; FIT2 piece 6: kept)
    const double req = req_us.value();
    const double core = std::max({double(s.link) / (C::LINK_B_CLK * fk), double(s.nreq_max) * req, per});
    const double ch = ch_time_us(cfg, ibw, w_tb, segs, s.rsz, s.occ, f, act_b, lb, strad);
    // (NAT-4: on a sub-device the doors' responses converge on its rectangle: their busiest link bounds the block)
    return {core, resp_link_priced(cfg) ? std::max(ch, l1_resp_link_us(cfg, Nt, ibw, w_tb, f)) : ch, s.nreq_max};
}

// The strip read's finish time as a fluid, in closed form (PLN, DESIGN §2.50): its busiest resource, each channel a
// pseudo-link of its bytes over (bytes / chb + requests x ra) and each NoC0 link LINK_B, time = the bytes through it /
// its capacity (cycles). It replaced the port-fair fluid's event loop (noc::portfair_finish, the flows landing one by
// one), which a fluid that keeps its busiest resource busy finishes at the same time. Not in the price since N14: only
// _pref's placement tie-break reads it, at DOOR_REF_BCLK and the door's per-read floor beyond the bytes (FIT2; DESIGN
// §2.18 N14 "Landed together", §2.39 a1)
double door_fluid(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                  double chb, double ra, double act_row) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, double, double, double>;
    static Memo<K, double> memo;
    return *memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb, segs, place, corner, chb, ra, act_row), [&] {
        const Layout& lay = need_layout(layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner));
        std::vector<noc::Route> paths;
        std::vector<double> sizes;
        std::array<double, 8> bank_b{}, bank_q{};
        for (size_t i = 0; i < lay.holder.size(); ++i) {
            const int64_t n0 = int64_t(i) * pcn, n1 = std::min(Nt, int64_t(i + 1) * pcn);
            for (const auto& [c0, wd, b] : segs) {
                const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + wd);
                if (lo < hi) {
                    const int64_t by = (hi - lo) * w_tb;
                    noc::Route p{noc::Link::ch(int(b))};
                    const auto rt = noc::route(0, noc::EP_NOC0[b], geo.phys(lay.holder[i]));
                    p.insert(p.end(), rt.begin(), rt.end());
                    paths.push_back(std::move(p));
                    sizes.push_back(double(by));
                    bank_b[b] += double(by);
                    bank_q[b] += 1;
                }
            }
        }
        if (act_row) {
            for (int b = 0; b < 8; ++b) {
                paths.push_back(noc::Route{noc::Link::ch(b)});
                sizes.push_back(act_row);
                bank_b[b] += act_row;
                bank_q[b] += act_row / 2048.0;
            }
        }
        noc::Caps caps;
        for (int b = 0; b < 8; ++b) {
            caps.special[noc::Link::ch(b)] = bank_b[b] ? bank_b[b] / (bank_b[b] / chb + bank_q[b] * ra) : chb;
        }
        std::map<noc::Link, double> load;
        for (size_t i = 0; i < paths.size(); ++i) {
            for (const auto& l : paths[i]) {
                load[l] += sizes[i];
            }
        }
        double t = 0.0;
        for (const auto& [l, v] : load) {
            t = std::max(t, v / caps.at(l));
        }
        return t;
    });
}

// The DRAM output's write load (CLK G33, DESIGN §2.18 CLK): every output page (row r, column c) goes to bank
// (r Nt + c) % 8's door on the writer's NoC; -> (the busiest link's pages, the busiest door's pages). Once the path
// backs up a link passes one page per door time whatever door it feeds (33-flit packets over 16-flit VC buffers,
// wormhole), so the write phase is max(both) x the door time per page (out_writer)
std::pair<int64_t, int64_t> write_link_pages(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner, int64_t Mt,
    int noc_) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, int64_t, int>;
    static Memo<K, std::pair<int64_t, int64_t>> memo;
    return *memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb, segs, place, corner, Mt, noc_), [&] {
        const Layout& lay = need_layout(layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner));
        const auto& EP = noc_ == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
        std::map<noc::Link, int64_t> link;
        std::map<XY, int64_t> door;
        for (size_t i = 0; i < lay.holder.size(); ++i) {
            const XY src = geo.phys(lay.holder[i]);
            const int64_t c_lo = int64_t(i) * pcn, c_hi = std::min(Nt, int64_t(i + 1) * pcn);
            for (int b = 0; b < 8; ++b) {
                int64_t cnt = 0;
                for (int64_t r = 0; r < Mt; ++r) {
                    for (int64_t col = c_lo; col < c_hi; ++col) {
                        if ((r * Nt + col) % 8 == b) {
                            ++cnt;
                        }
                    }
                }
                if (!cnt) {
                    continue;
                }
                const XY d = EP[b];
                door[d] += cnt;
                for (const auto& l : noc::route(noc_, src, d)) {
                    if (l.kind == noc::Link::Hop && l.noc == noc_) {
                        link[l] += cnt;
                    }
                }
            }
        }
        int64_t lm = 0, dm = 0;
        for (const auto& [l, v] : link) {
            lm = std::max(lm, v);
        }
        for (const auto& [d, v] : door) {
            dm = std::max(dm, v);
        }
        return std::make_pair(lm, dm);
    });
}

// the busiest bank's output pages under the interleaved page map (r Nt + c) % 8
int64_t out_door_pages(int64_t Mt, int64_t Nt) {
    std::array<int64_t, 8> cnt{};
    for (int64_t r = 0; r < Mt; ++r) {
        for (int64_t c = 0; c < Nt; ++c) {
            cnt[(r * Nt + c) % 8] += 1;
        }
    }
    return *std::max_element(cnt.begin(), cnt.end());
}

std::pair<double, double> out_writer(int64_t Mt, int64_t Nt, double st, double osc, bool dout, int64_t n,
                                     const Cfg* cfg, const Segs* segs, int64_t w_tb, double f) {
    const bool paced = dout && cfg != nullptr && cfg->geo.has_value() && segs != nullptr && f != 0.0;
    if (paced) {  // a DRAM output with its geometry: issue per flushed subblock + the paced doors (CLK / N14, §2.18)
        // PK (DESIGN.md 2.103): the tensor's th-row pages (pk_mt rows), each one write (th 16) or two of half a page
        // (th 8: amm_out_r1.h AMM_OW_PK); the subblock's writes are its tiles' pages (the core's mean over its subblocks)
        const bool pk = cfg->pk != 0;
        const int64_t np = cfg->pk == 4 ? 2 : 1;
        const double wb = pk ? double(cfg->pk_ob) / double(np) : 2048.0 * osc;  // bytes a write
        const auto [lp, dp] = write_link_pages(*cfg->geo, Nt, cfg->pcn, w_tb, *segs, cfg->place, cfg->corner,
                                               pk ? int64_t(cfg->pk_mt) : Mt, out_noc1(dout) ? 1 : 0);
        // the write phase in AICLK cycles: busiest link or door pages x the door's time per page. noc::wr_door_cyc is
        // N14's 45.8 cycles per 2 KB page scaled by page bytes (the default since DBK2), or with debug hook WRDOOR=1
        // the probe form WR_DOOR_PKT + WR_DOOR_FLIT x flits (held). DESIGN §2.18 N14, §2.33 round 16 and "DBK2"
        const double door = double(std::max(lp, dp)) * double(np) * noc::wr_door_cyc(wb);  // PWR (2.33 round 16)
        if (out_wflush()) {
            // writer RISC cycles per flushed subblock of st pages: (st + 1) x the issue floor, one per page and one per
            // subblock. Derived: noc::C_ISS_FLOOR (32, DESIGN §2.25); the form is N14's "writer issue per flushed
            // subblock" (§2.18), the per-subblock floor's own derivation is not recorded
            // FIT-3 (3): a posted page holds the command buffer while it streams (C_ISS_FLOOR + its flits)
            const double pg = (fit3_enabled() && out_posted()) ? posted_page_cyc(wb) : noc::C_ISS_FLOOR;
            const double wst = pk ? double(int64_t(cfg->pk_mt) * cfg->pcn * np) /
                                        double(std::max<int64_t>(1, (Mt / cfg->sh) * (cfg->pcn / cfg->sw)))
                                  : st;
            return {wst * pg + noc::C_ISS_FLOOR, door};
        }
        return {c2::writer_cycles("dram", st, "max", n), door};
    }
    // no geometry (tt_cfg) or an L1 output: MEAS_dm s1's writer table per subblock (cost2d writer_cycles), no door term
    return {c2::writer_cycles(dout ? "dram" : "l1", st, "max", n), 0.0};
}

// N12 read-ahead steal (DESIGN §2.18 N12): with 3+ in1 slots a door-paced door serves the near readers' next block
// before its last-merging reader's current one. Per bank: the reader with the smallest request-tree share s
// (noc::rr_shares, the round-robin shares per merge from the door) among n readers waits for the part (1 - n s) of the
// others' bytes; -> the worst bank's wait as a fraction of the busiest bank's bytes (simulate scales it by rd1ch).
// Measured: N12_TS stamps, attn_70b (0.5 x 3 x 34.8 KB / 46 B/clk = 1.13 k priced vs 1.1 k lag)
double readahead_steal(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                       bool corner) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool>;
    static Memo<K, double> memo;
    return *memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb, segs, place, corner), [&] {
        const auto lp = layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner);
        if (!lp->has_value()) {
            return 0.0;
        }
        const Layout& lay = **lp;
        std::vector<int> order;  // banks in first-appearance order (the Python dict)
        std::map<int, std::vector<std::pair<XY, int64_t>>> by;
        for (size_t i = 0; i < lay.holder.size(); ++i) {
            const int64_t n0 = int64_t(i) * pcn, n1 = std::min(Nt, int64_t(i + 1) * pcn);
            for (const auto& [c0, wd, b] : segs) {
                const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + wd);
                if (lo < hi) {
                    if (!by.contains(int(b))) {
                        order.push_back(int(b));
                    }
                    by[int(b)].emplace_back(geo.phys(lay.holder[i]), (hi - lo) * w_tb);
                }
            }
        }
        if (by.empty()) {
            return 0.0;
        }
        int64_t big = 0;
        bool first = true;
        for (int b : order) {
            int64_t s = 0;
            for (const auto& x : by[b]) {
                s += x.second;
            }
            if (first || s > big) {
                big = s;
                first = false;
            }
        }
        double worst = 0.0;
        for (int b : order) {
            const auto& fl = by[b];
            if (fl.size() < 2) {
                continue;
            }
            std::vector<XY> srcs;
            int64_t tot = 0;
            for (const auto& x : fl) {
                srcs.push_back(x.first);
                tot += x.second;
            }
            const auto sh = noc::rr_shares(0, srcs, noc::EP_NOC0[b]);
            size_t j = 0;
            for (size_t k = 1; k < fl.size(); ++k) {
                if (std::make_pair(sh[k], -fl[k].second) < std::make_pair(sh[j], -fl[j].second)) {
                    j = k;
                }
            }
            worst = std::max(worst, std::max(0.0, 1.0 - double(fl.size()) * sh[j]) * double(tot - fl[j].second));
        }
        return worst / double(big);
    });
}

// the strip reads' static request VC per bank: bank & 3 (wstream's rule), so readers of different doors in a column do
// not block each other head-of-line. Measured: exabox 234508 (gdn_inproj ibw 16 85.6 -> 76.8 us), DESIGN §2.18 N10
std::array<int, 8> strip_vcs() {  // _cost_bands.REQ_VC(b) & 3 (debug hook 1D_WVC unset)
    std::array<int, 8> v{};
    for (int b = 0; b < 8; ++b) {
        v[b] = (b & 3) & 3;
    }
    return v;
}

uint32_t strip_vcmap() {
    const auto vc = strip_vcs();
    uint32_t m = 0;
    for (int b = 0; b < 8; ++b) {
        m += uint32_t(vc[b] & 3) << (2 * b);
    }
    return m;
}

// Request head-of-line wait (cycles per K block) of the slowest strip reader on its path under strip_vcs
// (noc::hol_waits, N9 / N10: outstanding = ibw per flow, the piece time at CH_SHARED_BCLK, merge = true). 0 on every
// measured shape under bank & 3. DESIGN §2.18 N10 "Priced"; the clock is not an input (N15)
double strip_hol_cyc(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                     int64_t ibw) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, int64_t>;
    static Memo<K, double> memo;
    return *memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb, segs, place, corner, ibw), [&] {
        const auto lp = layout_ptr(geo, Nt, pcn, w_tb, segs, place, corner);
        if (!lp->has_value()) {
            return 0.0;
        }
        const Layout& lay = **lp;
        const auto vcb = strip_vcs();
        std::vector<std::pair<XY, XY>> flows;
        std::vector<int> vcs;
        std::vector<double> out;
        std::vector<size_t> core_of;
        std::map<XY, double> piece;
        for (size_t i = 0; i < lay.holder.size(); ++i) {
            const int64_t n0 = int64_t(i) * pcn, n1 = std::min(Nt, int64_t(i + 1) * pcn);
            for (const auto& [c0, wd, b] : segs) {
                const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + wd);
                if (lo < hi) {
                    const XY d = noc::EP_NOC0[b];
                    flows.emplace_back(geo.phys(lay.holder[i]), d);
                    vcs.push_back(vcb[b]);
                    out.push_back(double(ibw));
                    core_of.push_back(i);
                    auto it = piece.find(d);
                    const double v = double((hi - lo) * w_tb) / CH_SHARED_BCLK;
                    piece[d] = std::max(it != piece.end() ? it->second : 0.0, v);
                }
            }
        }
        const auto hw = noc::hol_waits(0, flows, vcs, out, piece, noc::REQ_DOOR_ACC, false, true);
        std::map<size_t, double> per_core;
        for (const auto& [k, t] : hw) {
            auto it = per_core.find(core_of[k]);
            per_core[core_of[k]] = std::max(it != per_core.end() ? it->second : 0.0, t);
        }
        double m = 0.0;
        bool first = true;
        for (const auto& [c, t] : per_core) {
            if (first || t > m) {
                m = t;
                first = false;
            }
        }
        return m;
    });
}

std::optional<std::pair<uint32_t, uint32_t>> slots(int64_t nb, bool in0_amm, int64_t ns1, int64_t Mt, int64_t pcn,
                                                   int64_t ibw, int64_t w_tb, int64_t budget, int64_t ocb,
                                                   int64_t atb, int64_t ptb = 4096) {
    // nslot rules (DESIGN §2.5): double-buffered when there are 2+ blocks; the amm in0 sender takes 3 slots (its
    // prefetch) from 3 blocks on, the tt sender 2; the strip CB takes ns1 (2 or 3) slots, 3 only from 3 blocks on
    const int64_t dbuf = nb > 1 ? 2 : 1;
    const int64_t s0 = (in0_amm && nb >= 3) ? 3 : dbuf;
    const int64_t s1 = std::min(ns1, nb >= 3 ? int64_t(3) : dbuf);
    // the CBs in L1: in0 slots + in1 slots + per output tile its CB bytes and a 4 KB fp32 partials tile (cb_intermed0)
    // (NAT8: ptb, the partials tile: 32 x tw fp32)
    if (Mt * ibw * s0 * atb + pcn * ibw * s1 * w_tb + Mt * pcn * (ocb + ptb) > budget) {
        return std::nullopt;
    }
    return std::make_pair(uint32_t(s0), uint32_t(s1));
}

std::vector<Cfg> candidates(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, int64_t w_tb,
                            std::pair<uint32_t, uint32_t> grid, int64_t budget, const CandKw& kw) {
    std::vector<Cfg> out;
    Segs segs;
    if (kw.segs && !kw.segs->empty()) {
        segs = *kw.segs;
    } else {
        for (const auto& s : c2::strip_segments(Nt)) {
            segs.push_back(s);
        }
    }
    const bool pair = kw.pair;
    auto ev = [&](int64_t d) { return !pair || d % 2 == 0; };
    const int64_t ncores = int64_t(grid.first) * grid.second;
    std::set<int64_t> pcns;
    for (int64_t n = 2; n <= ncores; ++n) {
        pcns.insert(cdiv(Nt, n));
    }
    // AMM_1D_PCN: a process environment switch (not a _debug.py hook): only this slice width (forced-config A / B runs)
    const char* pcn_only = std::getenv("AMM_1D_PCN");  // debug hook: only this slice width
    {  // PLAN2 (DESIGN.md 2.118): the slice layouts the loop below reads, filled ahead on the planner's threads (the memo
       // is process-wide; a layout is a function of its key; a failed one is not kept and fails again below)
        std::vector<std::tuple<int64_t, Place, bool>> keys;
        const std::vector<Place> places = kw.w_interleaved ? std::vector<Place>{Place::Blind} : kw.places;
        for (const int64_t pcn : pcns) {
            const int64_t n = cdiv(Nt, pcn);
            if (n < 2 || n > ncores || (pcn_only && *pcn_only && std::stoll(pcn_only) != pcn) ||
                (kw.pcn_only && int64_t(*kw.pcn_only) != pcn) || (!kw.w_interleaved && pcn * w_tb > noc::PKT_MAX)) {
                continue;
            }
            for (const bool corner : kw.corners) {
                for (const Place place : places) {
                    keys.emplace_back(pcn, place, corner);
                }
            }
        }
        plan_pool::par_for(keys.size(), [&](size_t i) {
            try {
                (void)layout_ptr(kw.geo, Nt, std::get<0>(keys[i]), w_tb, segs, std::get<1>(keys[i]), std::get<2>(keys[i]));
            } catch (const std::exception&) {
            }
        });
    }
    for (const int64_t pcn : pcns) {
        const int64_t n = cdiv(Nt, pcn);
        if (n < 2 || n > ncores) {
            continue;
        }
        if (pcn_only && *pcn_only && std::stoll(pcn_only) != pcn) {
            continue;
        }
        if (kw.pcn_only && int64_t(*kw.pcn_only) != pcn) {
            continue;
        }
        if (kw.th != 32 && pcn == 1 && debug::get_or("TH_P1", "1") == "0") {
            continue;  // TINY17 A / B only (DESIGN.md 2.97 TINY17, rule B): the th-row 1D held from pcn 1
        }
        if (!kw.w_interleaved && pcn * w_tb > noc::PKT_MAX) {
            continue;  // K17: a strip segment of one K row is one read request of at most one NoC packet
        }
        const int64_t last = Nt - (n - 1) * pcn;
        if (pair && (pcn % 2 || last % 2)) {
            continue;
        }
        // subblocks: width <= 4, h x w <= 4 (the fp32 Dst's half-sync holds 4 tiles); a wider padded width for the last
        // core except at HiFi4 (DESIGN §2.5 "Candidates")
        int64_t sw0 = 0, swp = 0;
        for (int64_t d = 1; d < 5; ++d) {
            if (pcn % d == 0 && last % d == 0 && ev(d)) {
                sw0 = d;
            }
            if (pcn % d == 0 && ev(d)) {
                swp = d;
            }
        }
        if (!sw0 || !swp) {
            throw std::invalid_argument("cost1d::candidates: no subblock width");
        }
        std::set<std::tuple<int64_t, int64_t, bool>> subs{{1, sw0, false}};
        // NWT R2: matmul_block (transposed tiles) takes whole subblocks only, as 2D
        if (swp > sw0 && fid != "HiFi4" && !kw.mmb) {
            subs.insert({1, swp, true});
        }
        for (const auto& [h_, sw, pad] : std::vector<std::tuple<int64_t, int64_t, bool>>(subs.begin(), subs.end())) {
            (void)h_;
            int64_t sh = 1;
            for (int64_t d = 1; d < 5; ++d) {
                if (Mt % d == 0 && d * sw <= 4) {
                    sh = d;
                }
            }
            if (sh > 1) {
                subs.insert({sh, sw, pad});
            }
        }
        if (kw.sub_only) {
            const int64_t a = kw.sub_only->first, b = kw.sub_only->second;
            subs.clear();
            if (Mt % a == 0 && pcn % b == 0 && ev(b)) {
                subs.insert({a, b, false});
            }
        }
        if (kw.pk) {  // PK (DESIGN.md 2.103): the mm_fast.h row MOP: subblocks at least as wide as tall
            std::erase_if(subs, [](const auto& t) { return std::get<0>(t) > std::get<1>(t); });
        }
        for (int64_t ibw = 1; ibw <= Kt; ++ibw) {
            if (Kt % ibw || ibw > 40) {  // ibw divides Kt, at most 40: a candidate-space choice (DESIGN §2.5)
                continue;
            }
            if (kw.ibw_only && int64_t(*kw.ibw_only) != ibw) {
                continue;
            }
            // TINY10 (DESIGN.md 2.97): the 1D on th-row tiles is offered only at block depths where the il read's price
            // is shown right on device: d = reads per reader per bank per block (ibw x the core's columns per bank;
            // Spec: 8 GDDR6 banks, a column's tiles in one bank when Nt % 8 == 0, the c_m40 case) at most IL_D_TINY.
            // Measured (Galaxy 295720, TINY7, M 40 th 8): price / measured 0.99-1.01 at d 8, 0.83-0.88 at d 16-32: the
            // deep block's start-up starvation (TINY9 295973: the laggard's block 0 served behind the others' first two
            // blocks, carried to the end) is not priced (§4 DBK-1), so deeper tiny blocks are not candidates
            if ((kw.th != 32 || (kw.pk && pk_d8())) && !kw.ibw_only && ibw * cdiv(pcn, IL_BANKS) > IL_D_TINY) {
                continue;
            }
            const int64_t nb = Kt / ibw;
            if (kw.pk && nb < std::atoi(debug::get_or("PK_NBMIN", "1").c_str())) {
                continue;  // TINY15 (DESIGN.md 2.97 TINY15): debug hook PK_NBMIN=N, A / B only
            }
            for (const bool in0 : kw.in0s) {
                // ns1 2 or 3 for strip weights from 3 blocks on (both priced); an interleaved weight's reader takes 2
                const std::vector<int64_t> ns1s =
                    (nb >= 3 && !kw.w_interleaved) ? std::vector<int64_t>{2, 3} : std::vector<int64_t>{2};
                for (const int64_t ns1 : ns1s) {
                    if (kw.ns1_only && int64_t(*kw.ns1_only) != ns1) {
                        continue;
                    }
                    const auto sl = slots(nb, in0, ns1, Mt, pcn, ibw, w_tb, budget, kw.ocb, kw.atb, 4096 * int64_t(kw.tw) / 32);
                    if (!sl || (in0 && sl->first < 3 && !kw.pk)) {
                        continue;  // "amm" with 2 slots is the "tt" sender's schedule (PK: the amm sender's layout)
                    }
                    if (in0 && kw.tra) {
                        continue;  // NAT-4: transpose_a swaps the tt sender's strides (automatmul's walks [M, K])
                    }
                    if (kw.tra && Mt * ibw * int64_t(sl->first) * kw.atb + pcn * ibw * int64_t(sl->second) * w_tb +
                                          Mt * pcn * (int64_t(kw.ocb) + 4096 * int64_t(kw.tw) / 32) + Mt * ibw * kw.atb > budget) {
                        continue;  // NAT-4: the transposed in0 block's CB
                    }
                    for (const auto& [sh, sw, pad] : subs) {
                        // NAT: a fused bias's CBs (the bias row, the bias pass's fp32 scratch subblock)
                        if (kw.bias && Mt * ibw * int64_t(sl->first) * kw.atb + pcn * ibw * int64_t(sl->second) * w_tb +
                                               Mt * pcn * (int64_t(kw.ocb) + 4096 * int64_t(kw.tw) / 32) + pcn * int64_t(kw.bias_tb) +
                                               sh * sw * 4096 * int64_t(kw.tw) / 32 >
                                           budget) {
                            continue;
                        }
                        for (const bool corner : kw.corners) {
                            const std::vector<Place> places =
                                kw.w_interleaved ? std::vector<Place>{Place::Blind} : kw.places;
                            for (const Place place : places) {
                                const auto lp = layout_ptr(kw.geo, Nt, pcn, w_tb, segs, place, corner);
                                if (!lp->has_value() || (place != Place::Blind && !corner)) {
                                    continue;
                                }
                                const Layout& lay = **lp;
                                Cfg c;
                                c.pcn = pcn;
                                c.n = n;
                                c.bbox = std::make_pair(lay.bx, lay.by);
                                c.ibw = ibw;
                                c.sh = sh;
                                c.sw = sw;
                                c.pad = pad;
                                c.in0_amm = in0;
                                c.corner = lay.ok;
                                c.nslot0 = sl->first;
                                c.nslot1 = sl->second;
                                c.Mt = Mt;
                                c.Nt = Nt;
                                c.place = place;
                                c.w_interleaved = kw.w_interleaved;
                                c.il = kw.il;
                                c.trb = kw.trb;
                                c.mmb = kw.mmb;
                                c.kt = uint32_t(Kt);
                                c.trb8 = trb8_q(kw.trb8, uint32_t(ibw), uint32_t(sw), uint32_t(w_tb));
                                c.tra = kw.tra;
                                c.rm = kw.rm;  // NAT12b
                                c.rm_wb = kw.rm_wb;  // NAT20
                                c.l1b = kw.l1b;
                                c.l1shr = kw.l1shr;
                                c.l1shc = kw.l1shc;
                                c.subdev = kw.subdev;
                                c.geo = kw.geo;
                                c.dst16 = kw.dst16;
                                c.tw = kw.tw;  // NAT8
                                if (kw.oscale != 1.0) {
                                    c.oscale = kw.oscale;
                                }
                                if (kw.ocb != 2048) {
                                    c.ocb = kw.ocb;
                                }
                                if (kw.atb != 2048) {
                                    c.atb = kw.atb;
                                }
                                c.th = kw.th;  // NAT7
                                c.pk = kw.pk;  // PK (DESIGN.md 2.103)
                                c.pk_pcn0 = kw.pk ? uint32_t(cdiv(Nt, ncores)) : 0u;  // TINY16
                                c.pk_rep = kw.pk != 0 && kw.pk_rep;                     // TINY17
                                c.pk_mt = kw.pk_mt;
                                c.pk_pb = kw.pk_pb;
                                c.pk_ob = kw.pk_ob;
                                c.bias = kw.bias;
                                // FAB: the dedicated in0 sender's variant of a blind / near corner amm config (one free die
                                // row below the box for the sender core)
                                const bool ded_ok = kw.ded && in0 && place != Place::Rows && lay.ok && !kw.subdev &&
                                                    !kw.tra && int64_t(lay.by) + 1 <= int64_t(kw.geo.gy);
                                if (ded_ok) {
                                    Cfg d = c;
                                    d.ded = true;
                                    out.push_back(std::move(d));
                                }
                                out.push_back(std::move(c));
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

// N15 P40: an in0 DRAM page block waits once at its channel behind the strip door's committed AXI bursts: the rest of
// the one in service (half on average) and the next, 1.5 x min(the busiest bank's request bytes, AXI_BURST) at the
// channel rate (cycles). Measured: P40, exabox 238258 / TTOP p04t03 (+176..+202 cycles at 4 KB), DESIGN §2.18 N15
double in0_door_wait(const Cfg& cfg, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, double f) {
    const double chb = noc::ch_bclk(f);
    double s = 0.0;
    if (cfg.w_interleaved || !cfg.geo) {
        s = double(w_tb);
    } else {
        const auto lp = layout_ptr(*cfg.geo, Nt, pcn, w_tb, segs, cfg.place, cfg.corner);
        const Layout& lay = need_layout(lp);
        bool any = false;
        for (int b = 0; b < 8; ++b) {
            if (lay.row_reqs[b]) {
                const double v = double(lay.row_bytes[b]) / double(lay.row_reqs[b]);
                s = !any ? v : (v > s ? v : s);
                any = true;
            }
        }
    }
    return 1.5 * std::min(s, AXI_BURST) / chb;
}

// ------------------------------------------------------------------------------------------------ NTP: the il read
// _mode1d.il_* (DESIGN.md 2.30): the in-place interleaved weight's read by the readers' row groups and the measured
// request-merge rule, coupled to the in0 sender chain and every group's compute. Same operations, same order, as the
// Python reference (parity).
namespace {

// IL_RT: the unloaded il request round trip (issue to response landed), cycles. Measured: DRM exabox 263451 (one bank,
// 1088 B requests), DESIGN §2.29. IL_ISS0 / IL_ISS: the il reader's issue cycles per block / per request. Measured: HRV
// job G, DESIGN §2.30. IL_DT / IL_T_REF: the fluid's time step (8 cycles, x ceil(read bound / IL_T_REF) for long
// reads): numerics only (fluid path, 1D_ILCF=0)
constexpr double IL_RT = 437.0, IL_ISS0 = 108.0, IL_ISS = 40.5, IL_DT = 8.0, IL_T_REF = 100000.0;
// IL_BUF: requests per router input VC buffer (one request = one flit; 16-flit VC buffers). Spec / model: ttsim's NoC
// model and NTP 266622's queue (C = 32 + 16 x hops), DESIGN §2.30, §4 IBW-1 round 9. IL_GX / IL_GY: the NoC torus,
// 17 x 12
constexpr int IL_BUF = 16, IL_GX = 17, IL_GY = 12;
// IBW (DESIGN.md 2.33, _mode1d.IL_SKEW / IL_NPH): the launch spread of a program's cores, every row group split into
// IL_NPH launch-phase classes starting at IL_SKEW p / (IL_NPH - 1) with 1 / IL_NPH of its requests.
// IL_SKEW: Measured: first-stamp spread 725-742 cycles over 32 or 64 readers (exabox 267265 Galaxy, NTP 267045 QB2),
// not fitted to a landing. IL_NPH: a resolution choice (4 -> 8 moves tra's prices <= 0.4 %; 2 does not resolve ibw 8
// vs 16). Both are read only by the fluid / request-level il paths (1D_ILCF=0), not by ILCF2
constexpr double IL_SKEW = 740.0;
constexpr int64_t IL_NPH = 4;

// Debug hook 1D_ILQ (_debug.py): "0" prices the il weight at CH_MED on one core's timeline (the pre-NTP price) instead
// of the il read; default on (DESIGN §2.30)
bool il_enabled() { return debug::get_or("1D_ILQ", "") != "0"; }

// IBW round 11 (DESIGN.md 2.33, §4 IBW-1 rounds 9-11): choose() refines the 1D il candidates with the request-level
// read (il_req.hpp); debug hook 1D_ILR=0: the fluid il price only (A / B)
// Debug hook 1D_ILR (_debug.py): "0" turns the request-level refine off; default on, but it runs only with 1D_ILCF=0
// (under ILCF2, the default, the closed form prices il and il_req.hpp is out of the planning path)
bool il_req_enabled() { return debug::get_or("1D_ILR", "") != "0"; }

// one request-level run (il_req_price, on this thread): simulate sets T_of (the output tail and the period / dispatch
// floor: T (us) as a non-decreasing function of the last block's compute end); simulate_il abandons the run once a hard
// lower bound on T passes limit(); bound_only: it computes the read's whole-run capacity bound on T only (lb)
struct IlReqCtx {
    const std::atomic<double>* best = nullptr;  // the walk's best T (us); nullptr: never abandoned
    double tie = 1.0, lim = INF, disp_bin = 0.0;
    bool bound_only = false, aborted = false;
    double lb = 0.0;
    std::function<double(double)> T_of;
    double limit() const { return best ? std::min(best->load() * tie, lim) : INF; }
};
thread_local IlReqCtx* t_ilr = nullptr;

// the il price applies to the plain in-place DRAM-interleaved weight (page k Nt + n), one device, its own die map
bool il_cf_enabled();
bool il_applies(const Cfg& cfg) {
    // BLK-1 (DESIGN.md 2.46): an [N, K] weight (trb: its page map and TRB8's reads) is priced by the closed form only
    // (ILCF2; the fluid / request-level paths know the [K, N] map only). A sub-device's rectangle stays outside: ILCF2
    // prices sub84 12-14 us against 17.2-18.6 measured (286847), a missing mechanism (§2.46 BLK-1)
    return cfg.w_interleaved && cfg.geo.has_value() && cfg.l1b == 0 && !cfg.subdev && il_enabled() &&
           (!cfg.trb || il_cf_enabled());
}

// BLK-1: the il read's page map. [K, N] (trb_kt 0): tile (k, n) at page k Nt + n; [N, K]: page n Kt + k, read tile by
// tile (q 0) or, with TRB8, as 8 reads of q tiles per column and K block (pages n Kt + k0 + r + 8 j, j < q: bank
// (n Kt + k0 + r) % 8, k0 a multiple of 8 q). A read's bytes: q x the tile (q 0: one tile)
struct IlMap {
    int64_t trb_kt = 0, q = 0;
    auto key() const { return std::make_pair(trb_kt, q); }
};
IlMap il_map(const Cfg& cfg) { return cfg.trb ? IlMap{int64_t(cfg.kt), int64_t(cfg.trb8)} : IlMap{}; }
// a column's reads per bank over K rows [0, kn) (kn a multiple of 8 q with TRB8): cnt[bank] += reads
void il_col_reads(const IlMap& m, int64_t Nt, int64_t col, int64_t kn, std::array<int64_t, 8>& cnt) {
    if (m.q) {
        for (int64_t r = 0; r < 8; ++r) {
            cnt[size_t((col * m.trb_kt + r) % 8)] += kn / (8 * m.q);
        }
        return;
    }
    for (int64_t k = 0; k < std::min<int64_t>(kn, 8); ++k) {  // the bank map repeats every 8 K rows
        const int64_t rep = (kn - k + 7) / 8;
        cnt[size_t((m.trb_kt ? col * m.trb_kt + k : k * Nt + col) % 8)] += rep;
    }
}

struct IlReaders {
    std::vector<std::array<int64_t, 4>> rd;  // (phys x, phys y, n0, ncols)
    int64_t snd = -1;
};

IlReaders il_readers(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb) {
    IlReaders r;
    const auto lay = layout(geo, Nt, pcn, w_tb, Segs{Seg{0, Nt, 0}}, Place::Blind, true);
    if (!lay) {
        throw std::invalid_argument("cost1d: no blind layout for the interleaved read");
    }
    for (size_t i = 0; i < lay->holder.size(); ++i) {
        const int64_t n0 = int64_t(i) * pcn;
        const XY p = geo.phys(lay->holder[i]);
        r.rd.push_back({p.first, p.second, n0, std::min(Nt, n0 + pcn) - n0});
        if (lay->holder[i] == lay->snd) {
            r.snd = int64_t(i);
        }
    }
    return r;
}

// ILCF2 (DESIGN.md 2.33 round 13): the il price in closed form (default); debug hook 1D_ILCF=0: the fluid il read and
// the request-level refine (1D_ILR) as before
// Debug hook 1D_ILCF (_debug.py): "0" switches ILCF2 off (A / B only)
bool il_cf_enabled() { return debug::get_or("1D_ILCF", "") != "0"; }
// IL0 (DESIGN.md 2.33 round 15): the in0 sender's chain in the il closed form (default); debug hook 1D_IL0=0: without it
// Debug hook 1D_IL0 (_debug.py): "0" drops the in0 sender's chain from the il closed form; default on
bool il0_enabled() { return debug::get_or("1D_IL0", "") != "0"; }
// ILNOC1 (round 12; default on since INT4): the program reads the shared-row door pair's cross banks on NoC1
// (mode1d_program.cpp, the same hook; 1D_ILNOC1=0: off in the price and the program alike)
// Debug hook 1D_ILNOC1 (_debug.py): "0" reads every il bank on NoC0 (price and program); default "1"
// KRN RD1_SPLIT: the cross-door tiles (1088 B and up) would be NoC1 reads over 1 KiB: every il bank read on NoC0
// KRN RD1_IL=1 (pricing study, with RD1_SPLIT): ILNOC1 kept, each cross-door tile read on NoC1 as a 1024 B piece and
// the rest (w_tb - 1024 B, 64 B for bf8) as a second command (il_load: both pieces' requests, flits and door slots)
// FAB (DESIGN.md 2.41 item 4): under the fabric bit ILNOC1 is kept and its cross tiles split (the kernel's amm_dram_read,
// in0r_il.cpp AMM_RD1); RD1_IL=0 (study) drops ILNOC1 instead
bool rd1_il_split() { return rd1_split() && debug::get_or("RD1_IL", fabric_bit() ? "1" : "0") == "1"; }
bool il_noc1_enabled() { return debug::get_or("1D_ILNOC1", "1") != "0" && (!rd1_split() || rd1_il_split()); }
// KRN item 4 pricing study (DESIGN.md 2.41), both with RD1_SPLIT and default off:
// RD1_ILH=1 (with RD1_IL): each cross-door tile read on NoC1 as two halves (544 + 544 B for bf8) instead of 1024 + 64 B
bool rd1_il_half() { return rd1_il_split() && debug::get_or("RD1_ILH", "0") == "1"; }
// RD1_IN0N0=1, option (a): the 1D in0 sender's DRAM pages read whole on NoC0 by the sender core's RISCV_0 (which also
// issues that core's in1 reads), handed to RISCV_1 through the in0 CB, multicast on NoC1 as before. Each RISC keeps one
// NoC: RISCV_0 NoC0 (in1 + in0 reads), RISCV_1 NoC1 (multicast, credits, posted output writes; a receiver's RISCV_1 its
// cross-door reads too), the TRISCs none
// RD1_IN0N0=2 (bound only): as 1 with the sender core's own in1 issue left out (a sender core with no weight columns)
bool rd1_in0n0() { const auto v = debug::get_or("RD1_IN0N0", "0"); return rd1_split() && (v == "1" || v == "2"); }
// DBK (DESIGN.md 2.33 round 17): in0r_il.cpp's block order (mode1d_program's il_order: the same choice). 0: round 12's
// (the default); A / B arms with a second in0 slot: 1 the next credit before the cross reads' barrier (1D_ILCRED=1),
// 2 one polling loop (1D_ILPOLL=1), 3 one event loop with no blocking wait (1D_ILEVT=1)
// Debug hooks 1D_ILEVT / 1D_ILPOLL / 1D_ILCRED (_debug.py): "1" selects order 3 / 2 / 1 (checked in that order);
// default order 0. Each was measured slower than order 0 (273809 / 273902 / 273808, §2.33 round 17)
int il_order(int64_t nslot0) {
    if (nslot0 < 2) {
        return 0;
    }
    if (debug::get_or("1D_ILEVT", "") == "1") {
        return 3;
    }
    if (debug::get_or("1D_ILPOLL", "") == "1") {
        return 2;
    }
    return debug::get_or("1D_ILCRED", "") == "1" ? 1 : 0;
}
// DBK: with orders 0 / 1 RISCV_0 pushes in1 block k (and then issues block k + 1) only after the NoC1 RISC's count,
// which follows block k's in0 data: in1 block k + 1 is delivered >= in0 block k's delivery + one reader block (issue +
// round trip). Priced in IL0's chains (debug hook 1D_ILA=0: not priced, A / B only)
// Edge (a) is deterministic (the kernel's order, measured 0.14-0.5 us after in0 multicast(k) on every block, 273615):
// derived, no constant. DESIGN §2.33 round 17 (mechanism C8) and round 18 ("Price")
// Debug hook 1D_ILA (_debug.py): "0" leaves edge (a) out of the il price; default on
bool il_a_enabled() { return debug::get_or("1D_ILA", "") != "0"; }
// the NoC1 endpoint of each channel (blackhole_140_arch.yaml dram_views, worker_endpoint[1], the views EP_NOC0 follows)
// Spec: tt-metal's blackhole_140_arch.yaml (the pre-relocation DRAM view, as noc::EP_NOC0; DESIGN §1.1)
constexpr std::array<XY, 8> EP_NOC1_IL{{{0, 1}, {0, 10}, {0, 4}, {0, 7}, {9, 1}, {9, 10}, {9, 4}, {9, 7}}};

// The read's loads of a layout: every door's reads (one channel per bank) and the busiest response link's packets, over
// both NoCs: own-side banks' responses on NoC0 (X then Y, +x / +y from the bank's NoC0 endpoint); with ILNOC1 the
// shared-row pair's cross bank (bank b_e for cores west of x 9, b_w for cores east; not the in0 sender's core) on NoC1
// (Y then X, -y / -x, from the bank's NoC1 endpoint). ncmax: the widest reader's columns.
struct IlLoad {
    std::array<double, 8> bank{};
    double link = 0.0;
    int64_t ncmax = 0;
    // KRN RD1_IL: per bank the requests and response flits (a split cross tile counts its two commands), the busiest
    // response link in flits, and the widest reader's requests per K row (its columns + its split pieces / Kt)
    std::array<double, 8> nreq{}, nfl{};
    std::array<double, 8> nreq1{}, nfl1{};  // of those, the NoC1 door's (the cross reads)
    double link_fl = 0.0;
    std::vector<std::pair<double, double>> rrow;  // per reader: (columns, split pieces per K row)
    bool xr = false;  // some reader reads a cross-door bank on NoC1 (in0r_il.cpp runs)
};

const IlLoad& il_load(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt, bool noc1, const IlMap& m) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, int64_t, bool, std::pair<int64_t, int64_t>, int>;
    static Memo<K, IlLoad> memo(0);  // PLAN2: process-wide, never cleared (callers keep the reference)
    // FAB: the cross tiles' split (rd1_il_split / rd1_il_half / RD1_ILX) is part of the load
    const int sp = (rd1_il_split() ? 1 : 0) | (rd1_il_half() ? 2 : 0) | (debug::get_or("RD1_ILX", "1") != "0" ? 4 : 0);
    const K key{geo, Nt, pcn, w_tb, Kt, noc1, m.key(), sp};
    return *memo.get(key, [&]() -> IlLoad {
    std::optional<std::pair<int, int>> pr;
    for (int bw = 0; bw < 4 && noc1 && !pr; ++bw) {
        for (int be = 4; be < 8; ++be) {
            if (noc::EP_NOC0[bw].second == noc::EP_NOC0[be].second) {
                pr = std::make_pair(bw, be);
                break;
            }
        }
    }
    const auto R = il_readers(geo, Nt, pcn, w_tb);
    IlLoad L;
    const double fl1 = double(w_tb / 64 + 1);  // flits per whole-tile response (64 B flits + the header)
    // (RD1_ILX=0, study only: the cross tiles whole)
    const bool xsp = rd1_il_split() && w_tb > int64_t(RD1_MAX) && debug::get_or("RD1_ILX", "1") != "0";
    // a split cross tile: a 1024 B response and a (w_tb - 1024) B one, each with its header
    // (RD1_ILH: two halves of w_tb / 2 B, each with its header)
    const int64_t xp1 = rd1_il_half() ? w_tb / 2 : int64_t(RD1_MAX);
    const double flx = xsp ? double((xp1 + 63) / 64 + 1) + double((w_tb - xp1 + 63) / 64 + 1) : fl1;
    std::array<std::vector<double>, 2> lkf{std::vector<double>(size_t(IL_GX * IL_GY * 2), 0.0),
                                           std::vector<double>(size_t(IL_GX * IL_GY * 2), 0.0)};
    std::array<std::vector<double>, 2> lk{std::vector<double>(size_t(IL_GX * IL_GY * 2), 0.0),
                                          std::vector<double>(size_t(IL_GX * IL_GY * 2), 0.0)};
    for (size_t i = 0; i < R.rd.size(); ++i) {
        const auto& r = R.rd[i];
        L.ncmax = std::max(L.ncmax, r[3]);
        std::array<int64_t, 8> cnt{};
        for (int64_t w = 0; w < r[3]; ++w) {
            il_col_reads(m, Nt, r[2] + w, Kt, cnt);
        }
        const int x0 = int(r[0]), y0 = int(r[1]);
        double xextra = 0.0;  // this reader's split pieces beyond one per tile
        for (int b = 0; b < 8; ++b) {
            if (!cnt[size_t(b)]) {
                continue;
            }
            const double c = double(cnt[size_t(b)]);
            L.bank[size_t(b)] += c;
            const bool n1 = pr && int64_t(i) != R.snd &&
                            ((b == pr->second && x0 < 9) || (b == pr->first && x0 > 9));
            L.xr = L.xr || n1;
            const double fl = n1 ? flx : fl1;
            L.nreq[size_t(b)] += (n1 && xsp) ? 2.0 * c : c;
            L.nfl[size_t(b)] += c * fl;
            if (n1) {
                L.nreq1[size_t(b)] += xsp ? 2.0 * c : c;
                L.nfl1[size_t(b)] += c * fl;
            }
            xextra += (n1 && xsp) ? c : 0.0;
            if (!n1) {
                int x = noc::EP_NOC0[size_t(b)].first, y = noc::EP_NOC0[size_t(b)].second;
                while (x != x0) {
                    lk[0][size_t((y * IL_GX + x) * 2)] += c;
                    lkf[0][size_t((y * IL_GX + x) * 2)] += c * fl;
                    x = (x + 1) % IL_GX;
                }
                while (y != y0) {
                    lk[0][size_t((y * IL_GX + x) * 2 + 1)] += c;
                    lkf[0][size_t((y * IL_GX + x) * 2 + 1)] += c * fl;
                    y = (y + 1) % IL_GY;
                }
            } else {
                int x = EP_NOC1_IL[size_t(b)].first, y = EP_NOC1_IL[size_t(b)].second;
                while (y != y0) {
                    lk[1][size_t((y * IL_GX + x) * 2 + 1)] += c;
                    lkf[1][size_t((y * IL_GX + x) * 2 + 1)] += c * fl;
                    y = (y - 1 + IL_GY) % IL_GY;
                }
                while (x != x0) {
                    lk[1][size_t((y * IL_GX + x) * 2)] += c;
                    lkf[1][size_t((y * IL_GX + x) * 2)] += c * fl;
                    x = (x - 1 + IL_GX) % IL_GX;
                }
            }
        }
        L.rrow.emplace_back(double(r[3]), xextra / double(std::max<int64_t>(1, Kt)));
    }
    for (int n = 0; n < 2; ++n) {
        L.link = std::max(L.link, *std::max_element(lk[size_t(n)].begin(), lk[size_t(n)].end()));
        L.link_fl = std::max(L.link_fl, *std::max_element(lkf[size_t(n)].begin(), lkf[size_t(n)].end()));
    }
    return L;
    });
}

// DBK (DESIGN.md 2.33 round 19): the barrier tail of the il read's blocks (default; debug hook 1D_ILTAIL=0: without
// it). The row's in0 multicast waits for the slowest reader's NoC0 barrier (in0r_il.cpp order 0), so each block ends
// on its laggards. A door serves its requests in the order its route tree merges them: one-flit requests, per-packet
// round robin at every router output (iSLIP, RTL port order NIU, Y, X), the door first in, first out (§4 DBK). The
// laggards' share of a block is the door work left when half its readers have finished: 1 - the median reader's last
// position in that order. Per block boundary the price adds that share of the block's read time, less the chain the
// next block pays anyway (the credit, multicast and flag, the reader's first issue and round trip).
// Provenance: the door order (the 1:1 interleave) is derived from the routes and the arbitration (SOC deck "bh noc
// deepdive": iSLIP, per-packet round robin); no new constant. FITTED: that the exposed part is the laggards' share
// past the MEDIAN reader, and that the overlap equals the next block's chain, are modelling choices read from the
// timelines and chosen because they fit the five measured points (Galaxy il_head 18 / 4, 8, 16; QB2 q27 m128 2 / 4,
// 2 / 16). Not derived: DESIGN §4 DBK-1, unresolved (§2.33 round 19 "What it does not settle")
// Debug hook 1D_ILTAIL (_debug.py): "0" leaves the barrier tail out of the il price (= il0's / 82382fe08e4's picks);
// default on
bool il_tail_enabled() { return debug::get_or("1D_ILTAIL", "") != "0"; }
// PRV-10 (DESIGN §2.42): ILCF2's third read bound from the measured door (noc::door_read_floor) instead of the
// unloaded slot loop at DOOR_LAT 162. Default since PRVA (DESIGN §2.44), landed together with the latest row's block
// landing in DBK (a)'s chains (il_late_enabled), never alone (alone it moves picks toward deeper blocks, measured slower:
// Galaxy q27_inproj_p128 2 / 32, 285764).
// Debug hook 1D_ILDOOR (_debug.py): "0" prices the unloaded slot loop at 162 instead (A / B only); default on
bool il_door_measured() { return debug::get_or("1D_ILDOOR", "") != "0"; }
// PRVA (DESIGN §2.44): DBK (a)'s in1 block, from in0 block k's delivery to in1 block k + 1 landed on the latest row, is
// the later of one unloaded reader block (T1) and the busiest door's block: in order 0 every row issues block k + 1 only
// after in0 block k (edge (a)), so the rows' requests of a block reach the door together; the door serves them first in,
// first out in the order its route tree merges them (§2.30, §2.33 round 18), and the row whose requests merge last
// lands when the door has served its whole block: IL_ISS0 + IL_RT + Rb / nb (Rb: ILCF2's read bound, the busiest door's
// or link's work; nb blocks). That row's landing, its compute and the in0 credit, multicast and flag of block
// k + 1 + nslot0 form the slot loop of nslot0 + 1 blocks (and the fill and the drain) priced in IL0's closed form; the
// slot count nslot0 is a parameter there. Derived: no new constant (IL_ISS0, IL_RT and Rb exist).
// Debug hook 1D_ILLATE (_debug.py): "0" keeps T1 alone (the unloaded reader block; A / B only); default on
bool il_late_enabled() { return debug::get_or("1D_ILLATE", "") != "0"; }
thread_local bool t_il_lb = false;  // lb_at: the tail's bound over every clock <= f (its overlap counts cycles)

// one request stream on a link into a door: its length and each reader's last request index
struct IlStream {
    int64_t len = 0;
    std::vector<std::pair<int32_t, int64_t>> last;
};
// round robin over the inputs in the given (RTL port) order, one request per non-empty input per round: request i of
// input s leaves at sum_t min(len_t, i) + #{t before s with len_t > i}
IlStream il_rr_merge(const std::array<const IlStream*, 3>& in) {
    IlStream o;
    for (const IlStream* a : in) {
        o.len += a ? a->len : 0;
    }
    for (size_t s = 0; s < in.size(); ++s) {
        if (!in[s]) {
            continue;
        }
        for (const auto& [r, i] : in[s]->last) {
            int64_t pos = 0;
            for (size_t t = 0; t < in.size(); ++t) {
                if (in[t]) {
                    pos += std::min(in[t]->len, i) + (t < s && in[t]->len > i ? 1 : 0);
                }
            }
            o.last.emplace_back(r, pos);
        }
    }
    return o;
}

// PLAN2 (DESIGN.md 2.118): a layout's il readers, process-wide (one per layout, every ibw)
std::shared_ptr<const IlReaders> il_readers_memo(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb) {
    using KR = std::tuple<Geo, int64_t, int64_t, int64_t>;
    static Memo<KR, IlReaders> memo;
    return memo.get(std::forward_as_tuple(geo, Nt, pcn, w_tb), [&] { return il_readers(geo, Nt, pcn, w_tb); });
}

// the laggards' share of a block at the busiest door (the most requests per block, NoC0 and NoC1; ties: the largest
// share): 1 - the median over its NoC0 readers of (last position + 1) / the door's NoC0 requests, every reader's
// requests of block 0 issued at once and merged along the NoC0 routes (X then Y) into the door
double il_tail_frac(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt, bool noc1, int64_t ibw,
                    const IlMap& m) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, int64_t, bool, int64_t, std::pair<int64_t, int64_t>>;
    static Memo<K, double> memo;  // PLAN2: process-wide
    const K key{geo, Nt, pcn, w_tb, Kt, noc1, ibw, m.key()};
    return *memo.get(key, [&]() -> double {
    std::optional<std::pair<int, int>> pr;
    for (int bw = 0; bw < 4 && noc1 && !pr; ++bw) {
        for (int be = 4; be < 8; ++be) {
            if (noc::EP_NOC0[bw].second == noc::EP_NOC0[be].second) {
                pr = std::make_pair(bw, be);
                break;
            }
        }
    }
    const auto Rp = il_readers_memo(geo, Nt, pcn, w_tb);  // the layout's readers (one per layout, every ibw)
    const IlReaders& R = *Rp;
    const size_t nr = R.rd.size();
    std::vector<std::array<int64_t, 8>> d0(nr);  // block 0's NoC0 requests per reader and door
    std::array<int64_t, 8> tot{};
    for (size_t i = 0; i < nr; ++i) {
        const auto& r = R.rd[i];
        std::array<int64_t, 8> cnt{};
        for (int64_t w = 0; w < r[3]; ++w) {
            il_col_reads(m, Nt, r[2] + w, std::min(ibw, Kt), cnt);
        }
        for (int b = 0; b < 8; ++b) {
            tot[size_t(b)] += cnt[size_t(b)];
            const bool n1 = pr && int64_t(i) != R.snd &&
                            ((b == pr->second && r[0] < 9) || (b == pr->first && r[0] > 9));
            if (!n1) {
                d0[i][size_t(b)] += cnt[size_t(b)];
            }
        }
    }
    const int64_t tmax = *std::max_element(tot.begin(), tot.end());
    double best = 0.0;
    for (int b = 0; b < 8; ++b) {
        if (tot[size_t(b)] != tmax) {
            continue;
        }
        const int xd = noc::EP_NOC0[size_t(b)].first, yd = noc::EP_NOC0[size_t(b)].second;
        std::map<std::pair<int, int>, IlStream> niu;  // (x, y) -> the reader's own requests (one reader a core)
        for (size_t i = 0; i < nr; ++i) {
            if (d0[i][size_t(b)] > 0) {
                auto& s = niu[{int(R.rd[i][0]), int(R.rd[i][1])}];
                s.len = d0[i][size_t(b)];
                s.last = {{int32_t(i), d0[i][size_t(b)] - 1}};
            }
        }
        if (niu.empty()) {
            continue;
        }
        auto at = [&](int x, int y) -> const IlStream* {
            const auto it = niu.find({x, y});
            return it == niu.end() ? nullptr : &it->second;
        };
        // each row's X chain (+x, wrapping) into the door column, then the door column's Y chain (+y) into the door
        std::vector<IlStream> rowx(static_cast<size_t>(IL_GY));
        for (int y = 0; y < IL_GY; ++y) {
            IlStream s;
            for (int j = 1; j < IL_GX; ++j) {
                const int x = (xd + j) % IL_GX;
                const IlStream* a = at(x, y);
                if (a) {
                    s = il_rr_merge({a, nullptr, s.len ? &s : nullptr});
                }
            }
            rowx[size_t(y)] = std::move(s);
        }
        IlStream col;
        for (int j = 1; j <= IL_GY; ++j) {
            const int y = (yd + j) % IL_GY;
            const IlStream* a = y == yd ? nullptr : at(xd, y);
            const IlStream* xr = rowx[size_t(y)].len ? &rowx[size_t(y)] : nullptr;
            if (a || xr) {
                col = il_rr_merge({a, col.len ? &col : nullptr, xr});
            }
        }
        std::vector<double> fr;
        for (const auto& [r, pos] : col.last) {
            fr.push_back(double(pos + 1) / double(col.len));
        }
        std::sort(fr.begin(), fr.end());
        const size_t m = fr.size();
        const double med = m % 2 ? fr[m / 2] : 0.5 * (fr[m / 2 - 1] + fr[m / 2]);
        best = std::max(best, 1.0 - med);
    }
    return best;
    });
}

// BLK-1b (DESIGN.md 2.46): the [N, K] weight's read (trb) priced with share starvation (il_starve) in place of DBK-1's
// fitted barrier tail. Debug hook 1D_ILSTV (_debug.py): "0" prices trb with DBK-1's tail as before (A / B only);
// default on
bool il_stv_enabled() { return debug::get_or("1D_ILSTV", "") != "0"; }
// PLN2 (DESIGN.md 2.54, PLN-3): il_starve's clock grid (its feasibility envelope, in the price below). A numerical
// resolution, not a fitted value: a price between grid points is il_starve's at the grid point above (an upper bound in
// cycles: the door terms of up to one step more)
constexpr double STV_F_STEP = 0.025;
// the grid point at or above f (exact in integer MHz), at most F_MAX
double stv_grid_up(double f) {
    const double step_mhz = STV_F_STEP * 1e3;
    const double g = std::ceil(std::nearbyint(f * 1e6) / (step_mhz * 1e3)) * step_mhz / 1e3;
    return std::min(g, clk::F_MAX);
}
// a door column's four doors (banks 0-3 at x 0, 4-7 at x 9) share one request queue (request VC 1, §2.30)
constexpr int IL_COL_DOORS = 4;

// BLK-1b: the requests a door column holds in arrival order: its doors' accepted reads (4 doors x DOOR_RD) plus IL_BUF
// per router hop between the door and its nearest merge (the nearest reader row on the NoC0 +y path); the NTP
// column queue C = 32 + 16 x hops (§2.30). Requests further up wait in the merges, where round robin serves the near
// inputs first. Taken at the busiest door (as il_tail_frac: NoC0 requests, the ILNOC1 cross banks left out); among
// equally busy doors the smallest C
int64_t il_fifo_cap(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt, bool noc1, int64_t ibw,
                    const IlMap& m) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, int64_t, bool, int64_t, std::pair<int64_t, int64_t>>;
    static Memo<K, int64_t> memo;  // PLAN2: process-wide
    const K key{geo, Nt, pcn, w_tb, Kt, noc1, ibw, m.key()};
    return *memo.get(key, [&]() -> int64_t {
    std::optional<std::pair<int, int>> pr;
    for (int bw = 0; bw < 4 && noc1 && !pr; ++bw) {
        for (int be = 4; be < 8; ++be) {
            if (noc::EP_NOC0[bw].second == noc::EP_NOC0[be].second) {
                pr = std::make_pair(bw, be);
                break;
            }
        }
    }
    const auto Rp = il_readers_memo(geo, Nt, pcn, w_tb);
    const IlReaders& R = *Rp;
    const size_t nr = R.rd.size();
    std::vector<std::array<int64_t, 8>> d0(nr);  // block 0's NoC0 requests per reader and door
    std::array<int64_t, 8> tot{};
    for (size_t i = 0; i < nr; ++i) {
        const auto& r = R.rd[i];
        std::array<int64_t, 8> cnt{};
        for (int64_t w = 0; w < r[3]; ++w) {
            il_col_reads(m, Nt, r[2] + w, std::min(ibw, Kt), cnt);
        }
        for (int b = 0; b < 8; ++b) {
            tot[size_t(b)] += cnt[size_t(b)];
            const bool n1 = pr && int64_t(i) != R.snd &&
                            ((b == pr->second && r[0] < 9) || (b == pr->first && r[0] > 9));
            if (!n1) {
                d0[i][size_t(b)] += cnt[size_t(b)];
            }
        }
    }
    const int64_t tmax = *std::max_element(tot.begin(), tot.end());
    int64_t cap = -1;
    for (int b = 0; b < 8; ++b) {
        if (tot[size_t(b)] != tmax) {
            continue;
        }
        const int yd = noc::EP_NOC0[size_t(b)].second;
        int64_t hmin = -1;
        for (size_t i = 0; i < nr; ++i) {
            if (d0[i][size_t(b)] > 0) {
                const int64_t h = ((int64_t(yd) - R.rd[i][1]) % IL_GY + IL_GY) % IL_GY;  // +y hops to the door row
                hmin = hmin < 0 ? h : std::min(hmin, h);
            }
        }
        if (hmin >= 0) {
            const int64_t c = int64_t(noc::DOOR_RD) * IL_COL_DOORS + int64_t(IL_BUF) * hmin;
            cap = cap < 0 ? c : std::min(cap, c);
        }
    }
    if (cap < 0) {
        cap = int64_t(noc::DOOR_RD) * IL_COL_DOORS;
    }
    return cap;
    });
}

// BLK-1b: the il read of an [N, K] weight with share starvation, per block in max-plus (cycles from the first issue).
// The busiest door serves, first in first out, the fast readers' blocks (F: every reader but the slowest, DF door
// cycles a block) and the in0 sender's block reads (D0w a block, din). The slowest reader S, the farthest from the
// door's merges, reaches that queue only when the backlog ahead of it has fallen to the column queue's capacity
// (Cw door cycles: il_fifo_cap's requests over the column's doors): until then the merges' round robin serves the
// near inputs, whose newer blocks overtake S. So S's block lands at the end of the work that arrived before the
// backlog first fell to Cw (288011's zones: pcn 3 ibw 8's slow row lands block 0 after the fast rows' blocks 0-2).
// The fast readers run ahead of S by the slot window: in1 block k + 1 is issued after in0 block k (edge (a), ea:
// in0r_il.cpp order 0 / 1) or after the reader's own block k + 1 - nslot1 is computed, and in0 block k is sent
// only when every core, S included, has computed block k - nslot0. The in0 sender's chain: its read of block k after
// its multicast of block k - 1 (and its own slot), the read's landing (door queue, rd0, L0), credits, multicast mc0
// and flag fl0. Every core computes block k (tb) once its in1 and in0 block k have landed and block k - 1 is done.
// F's first reader re-issues after its own block (its requests first in the queue: one reader chain c); F's last
// reader lands at the end of F's block. Read end: the later of S's and F's last landings; C_last: the later
// compute end + reload. One pass over the blocks: each quantity is computed once its inputs are known; an item is
// queued in arrival order and only items arriving before S's queue entry can delay S (later ones depend on S's own
// landing). No fitted constant: IL_ISS0 / IL_ISS / IL_RT (measured), the door rate (CH_GBPS), DOOR_RD, IL_BUF, the
// program's slots and the in0 chain's terms.
struct IlStv {
    double read_end = 0.0, c_last = 0.0;
};
IlStv il_starve(int64_t nb, int64_t ns0, int64_t ns1, bool ea, double DF, double D0w, bool din, double Cw,
                double door1, double rq, double tb, double rl, double cred, double mc0, double fl0, double L0,
                double rd0) {
    constexpr double NEG = -1e300;
    const double UNK = std::numeric_limits<double>::quiet_NaN();
    const auto kn = [](double v) { return !std::isnan(v); };
    const size_t N = size_t(nb);
    std::vector<double> AF(N, UNK), LF1(N, UNK), LFL(N, UNK), CF1(N, UNK), CFL(N, UNK), A0(N, UNK), R0(N, UNK),
        D0(N, UNK), LS(N, UNK), CS(N, UNK);
    const double c_tail = IL_ISS * (rq - 1.0) + IL_RT;  // a reader's last request's issue and round trip
    auto at = [&](const std::vector<double>& v, int64_t k) { return k < 0 ? NEG : v[size_t(k)]; };
    int64_t pD = 0, pF1 = 0, pFL = 0, pS = 0, i0 = 0, iF = 0;
    double fe = NEG;  // the queue's end (its last item's service end)
    auto derive = [&]() {
        bool ch = true;
        while (ch) {
            ch = false;
            while (pD < nb && kn(R0[size_t(pD)]) && kn(at(CS, pD - ns0)) && kn(at(CFL, pD - ns0))) {
                const double g = pD >= ns0 ? std::max(CS[size_t(pD - ns0)], CFL[size_t(pD - ns0)]) + cred : NEG;
                D0[size_t(pD)] = std::max(R0[size_t(pD)], g) + mc0 + fl0;
                ++pD;
                ch = true;
            }
            const auto chain = [&](std::vector<double>& X, const std::vector<double>& L, int64_t& p) {
                while (p < nb && p < pD && kn(L[size_t(p)])) {
                    X[size_t(p)] = std::max({L[size_t(p)], D0[size_t(p)], at(X, p - 1)}) + tb;
                    ++p;
                    ch = true;
                }
            };
            chain(CF1, LF1, pF1);
            chain(CFL, LFL, pFL);
            chain(CS, LS, pS);
        }
    };
    auto arr_in0 = [&]() -> double {
        if (i0 >= nb) {
            return UNK;
        }
        const size_t k = size_t(i0);
        if (!kn(A0[k])) {
            const double a = i0 == 0 ? 0.0 : D0[k - 1] - fl0;
            const double b = at(CF1, i0 - ns0);
            if (!kn(a) || !kn(b)) {
                return UNK;
            }
            A0[k] = std::max(a, b);
        }
        return A0[k] + IL_ISS0 + IL_ISS;
    };
    auto arr_F = [&]() -> double {
        if (iF >= nb) {
            return UNK;
        }
        const size_t k = size_t(iF);
        if (!kn(AF[k])) {
            if (iF == 0) {
                AF[k] = 0.0;
            } else {
                const double e = ea ? D0[k - 1] : NEG, s = at(CF1, iF - ns1);
                if (!kn(LF1[k - 1]) || !kn(e) || !kn(s)) {
                    return UNK;
                }
                AF[k] = std::max({LF1[k - 1], e, s});
            }
        }
        return AF[k] + IL_ISS0 + IL_ISS;
    };
    // queue the earliest item whose arrival is known and <= lim; its arrival, or UNK. On a tie the in0 block goes
    // first: F's block reaches the door over its readers' issue (IL_ISS a request), the in0 block's few pages per
    // bank with the sender's first issue
    auto next = [&](double lim) -> double {
        derive();
        const double a0 = arr_in0(), aF = arr_F();
        const bool okF = kn(aF) && aF <= lim, ok0 = kn(a0) && a0 <= lim;
        if (okF && (!ok0 || aF < a0)) {
            const size_t k = size_t(iF);
            const double s = std::max(aF, fe);
            fe = s + DF;
            LF1[k] = s + c_tail;  // F's first reader: its requests first in its block (s >= its arrival)
            LFL[k] = fe + IL_RT;
            ++iF;
            return aF;
        }
        if (ok0) {
            const size_t k = size_t(i0);
            double e = NEG;
            if (din) {
                e = std::max(a0, fe) + D0w;
                fe = e;
            }
            R0[k] = std::max(e, A0[k] + rd0) + L0;
            ++i0;
            return a0;
        }
        return UNK;
    };
    for (int64_t j = 0; j < nb; ++j) {
        derive();
        const size_t k = size_t(j);
        double is = 0.0;
        if (j > 0) {
            const double e = ea ? D0[k - 1] : NEG, s = at(CS, j - ns1);
            if (!kn(LS[k - 1]) || !kn(e) || !kn(s)) {
                return {};  // (not reached: S's inputs precede its block)
            }
            is = std::max({LS[k - 1], e, s});
        }
        const double a = is + IL_ISS0 + IL_ISS * rq;  // S's last request queued
        while (kn(next(a))) {
        }
        double E = fe, t = a;
        while (E - t > Cw) {
            const double x = next(E - Cw);
            if (!kn(x)) {
                break;
            }
            t = x;
            E = fe;
        }
        LS[k] = std::max(E, a) + door1 + IL_RT;
    }
    while (kn(next(std::numeric_limits<double>::infinity()))) {
    }
    derive();
    const size_t l = N - 1;
    if (!kn(CS[l]) || !kn(CFL[l])) {
        return {};
    }
    return {std::max(LS[l], LFL[l]), std::max(CS[l], CFL[l]) + rl};
}

// f_L: the busiest NoC0 response link's load in bank streams (each (reader, bank) flow weighted by its share of the
// bank's reads), for il_rate's link bound. DESIGN §2.29 (the row-11 response links: 1.45-1.65 on the dies measured)
double il_link_load(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt) {
    const auto R = il_readers(geo, Nt, pcn, w_tb);
    std::array<int64_t, 8> tot{};
    std::vector<std::array<int64_t, 8>> cnt;
    for (const auto& r : R.rd) {
        std::array<int64_t, 8> c{};
        for (int64_t k = 0; k < Kt; ++k) {
            for (int64_t n = r[2]; n < r[2] + r[3]; ++n) {
                c[(k * Nt + n) % 8] += 1;
            }
        }
        for (int b = 0; b < 8; ++b) {
            tot[b] += c[b];
        }
        cnt.push_back(c);
    }
    std::map<std::pair<XY, XY>, double> load;
    for (size_t i = 0; i < R.rd.size(); ++i) {
        for (int b = 0; b < 8; ++b) {
            if (cnt[i][b] == 0) {
                continue;
            }
            int x = noc::EP_NOC0[b].first, y = noc::EP_NOC0[b].second;
            const int dx = int(R.rd[i][0]), dy = int(R.rd[i][1]);
            while (x != dx) {
                const int nx = (x + 1) % IL_GX;
                load[{{x, y}, {nx, y}}] += double(cnt[i][b]) / double(tot[b]);
                x = nx;
            }
            while (y != dy) {
                const int ny = (y + 1) % IL_GY;
                load[{{x, y}, {x, ny}}] += double(cnt[i][b]) / double(tot[b]);
                y = ny;
            }
        }
    }
    double m = 0.0;
    bool any = false;
    for (const auto& [l, v] : load) {
        m = !any ? v : (v > m ? v : m);
        any = true;
    }
    return m;
}

// The il read's per-bank rate r (B per AICLK cycle; the fluid path and its lower bound, 1D_ILCF=0): r = min(door, link
// payload / f_L). Door = CH_GBPS / f x door_hol_frac(4) (a column's four doors behind one request FIFO, 0.894; IBW
// round 6, §2.33); link payload = w_tb / (w_tb / 64 + 1) B per flit cycle (a 1088 B response is 18 flits: 60.44 B per
// link cycle). Derived: routes, placement, flit count (DESIGN §2.29 "Nothing fitted")
double il_rate(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt, double f) {
    // INT2: the door model shared with the 2D strip read (noc::CH_GBPS, noc::door_hol_frac, noc::DOOR_RD)
    return std::min(noc::CH_GBPS / f * noc::door_hol_frac(4),
                    (double(w_tb) / double(w_tb / 64 + 1)) / il_link_load(geo, Nt, pcn, w_tb, Kt));
}

struct IlGroups {
    std::vector<std::pair<int64_t, int64_t>> keys;  // (y, side): 1 = east of x 9
    std::vector<int64_t> nrd, nreq;
    std::vector<std::vector<std::array<std::vector<double>, 2>>> arr;  // [g][k][column][j]
    int64_t sg = 0;
    std::vector<double> ph;  // IBW: each (phase) group's launch
};

// NTP (DESIGN §2.30): the readers' row groups (physical row, side of x 9): the request streams the merge rule serves;
// per block and group the requests to each door column (banks 0-3 west column 0, 4-7 east column 9). Fluid path only
IlGroups il_groups(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, int64_t Kt, int64_t ibw) {
    const auto R = il_readers(geo, Nt, pcn, w_tb);
    IlGroups G;
    std::set<std::pair<int64_t, int64_t>> ks;
    for (const auto& r : R.rd) {
        ks.insert({r[1], r[0] > 9 ? 1 : 0});
    }
    G.keys.assign(ks.begin(), ks.end());
    auto gi = [&](const std::array<int64_t, 4>& r) {
        const std::pair<int64_t, int64_t> k{r[1], r[0] > 9 ? 1 : 0};
        return int64_t(std::lower_bound(G.keys.begin(), G.keys.end(), k) - G.keys.begin());
    };
    const size_t ng = G.keys.size();
    G.nrd.assign(ng, 0);
    G.nreq.assign(ng, 0);
    for (const auto& r : R.rd) {
        const int64_t g = gi(r);
        G.nrd[g] += 1;
        G.nreq[g] = std::max(G.nreq[g], ibw * r[3]);
    }
    const int64_t nb = Kt / ibw;
    G.arr.resize(ng);
    for (size_t g = 0; g < ng; ++g) {
        G.arr[g].resize(nb);
        for (int64_t k = 0; k < nb; ++k) {
            G.arr[g][k][0].assign(G.nreq[g], 0.0);
            G.arr[g][k][1].assign(G.nreq[g], 0.0);
        }
    }
    for (const auto& r : R.rd) {
        const int64_t g = gi(r);
        for (int64_t k = 0; k < nb; ++k) {
            int64_t j = 0;
            for (int64_t h = 0; h < ibw; ++h) {
                const int64_t base = (k * ibw + h) * Nt + r[2];
                for (int64_t w = 0; w < r[3]; ++w) {
                    G.arr[g][k][(base + w) % 8 < 4 ? 0 : 1][j] += 1.0;
                    ++j;
                }
            }
        }
    }
    G.sg = R.snd >= 0 ? gi(R.rd[R.snd]) : int64_t(ng) - 1;
    // IBW: IL_NPH launch-phase classes per row group (consecutive: a stream's groups stay adjacent)
    IlGroups H;
    const double sc = 1.0 / double(IL_NPH);
    for (size_t g = 0; g < ng; ++g) {
        for (int64_t p = 0; p < IL_NPH; ++p) {
            H.keys.push_back(G.keys[g]);
            H.nrd.push_back(G.nrd[g]);
            H.nreq.push_back(G.nreq[g]);
            auto a = G.arr[g];
            for (auto& blk : a) {
                for (auto& col : blk) {
                    for (double& v : col) {
                        v = v * sc;
                    }
                }
            }
            H.arr.push_back(std::move(a));
            H.ph.push_back(IL_SKEW * double(p) / double(IL_NPH - 1));
        }
    }
    H.sg = G.sg * IL_NPH + IL_NPH / 2;
    return H;
}

double il_sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) {
        s += x;
    }
    return s;
}

// il_coupled: the read's fluid. gate(g, k, land) -> the earliest start of group g's block k (nullopt: not known yet)
template <class Gate>
std::vector<std::vector<std::optional<double>>> il_coupled(const IlGroups& G, int64_t Kt, int64_t Nt, int64_t nb,
                                                           int64_t w_tb, double R, Gate&& gate) {
    const int64_t ng = int64_t(G.keys.size());
    const double Rs = 4.0 * R;  // a door column's four doors are one server of 4 r (one request VC: one FIFO, §2.30)
    // _mode1d: IL_DT x ceil(read bound / IL_T_REF) (numerics only)
    const double dt = IL_DT * double(std::max<int64_t>(1, int64_t(std::ceil(double(Kt * Nt * w_tb) / 8.0 / R / IL_T_REF))));
    std::vector<int64_t> blk(ng, 0), ptr(ng, 0);
    std::vector<double> start(G.ph), left(ng, 0.0), wait(ng, 0.0);  // IBW: each phase class starts at its launch
    std::vector<bool> started(ng, true), done(ng, false);
    std::vector<std::array<double, 2>> pend(ng, {0.0, 0.0});
    for (int64_t g = 0; g < ng; ++g) {
        left[g] = il_sum(G.arr[g][0][0]) + il_sum(G.arr[g][0][1]);
    }
    std::array<std::deque<std::pair<int64_t, double>>, 2> fifo;
    std::array<double, 2> occ{0.0, 0.0};
    std::vector<std::vector<std::optional<double>>> land(ng, std::vector<std::optional<double>>(nb));
    double t = 0.0;
    int64_t ndone = 0;
    const int64_t yd = 11;  // the door row the merge order is counted from (row 11: doors 0 and 4, §2.29 / §2.30)
    // ILFAST: the gate is a function of the landings (the coupled loop advances on them; with them unchanged a call
    // makes no progress and returns what it returned). The first gate call after a landing is still made where the
    // reference makes it (it advances the loop then); after it, a known gate is reused and an unknown one not re-asked
    // until the next landing
    int64_t land_gen = 0, adv_gen = -1;
    std::vector<int64_t> gk(ng, -1), miss_gen(ng, -1);
    std::vector<double> gv(ng, 0.0);
    while (ndone < ng) {
        for (int64_t g = 0; g < ng; ++g) {
            if (done[g] || !started[g]) {
                continue;
            }
            const auto& a = G.arr[g][blk[g]];
            // request j reaches the door column at the block start + its issue (IL_ISS0 + IL_ISS (j + 1)) + half the
            // round trip
            while (ptr[g] < G.nreq[g] && start[g] + IL_ISS0 + IL_ISS * double(ptr[g] + 1) + IL_RT / 2 <= t) {
                pend[g][0] += a[0][ptr[g]];
                pend[g][1] += a[1][ptr[g]];
                ptr[g] += 1;
            }
        }
        for (int s = 0; s < 2; ++s) {
            double out = Rs * dt / double(w_tb);
            auto& q = fifo[s];
            while (out > 1e-12 && !q.empty()) {
                const int64_t g = q.front().first;
                const double a = q.front().second;
                const double d = a < out ? a : out;
                left[g] -= d;
                out -= d;
                occ[s] -= d;
                if (a - d <= 1e-12) {
                    q.pop_front();
                } else {
                    q.front().second = a - d;
                }
            }
            // streams: column 0 one per row, column 9 one per (row, side)
            std::vector<std::pair<std::pair<int64_t, int64_t>, std::vector<int64_t>>> streams;
            for (int64_t g = 0; g < ng; ++g) {
                if (pend[g][s] > 1e-9) {
                    const std::pair<int64_t, int64_t> sk{G.keys[g].first, s == 1 ? G.keys[g].second : 0};
                    if (!streams.empty() && streams.back().first == sk) {
                        streams.back().second.push_back(g);
                    } else {
                        streams.push_back({sk, {g}});
                    }
                }
            }
            if (streams.empty()) {
                continue;
            }
            auto hop = [&](int64_t y) { return ((yd - y) % IL_GY + IL_GY) % IL_GY; };
            std::stable_sort(streams.begin(), streams.end(), [&](const auto& a, const auto& b) {
                const int64_t ha = hop(a.first.first), hb = hop(b.first.first);
                return ha != hb ? ha < hb : a.first.second < b.first.second;
            });
            // the column's queue below its first merge: 4 doors x DOOR_RD accepted reads + IL_BUF per hop (NTP: C =
            // 32 + 16 x hops requests, DESIGN §2.30); the merge rule fills it, each backed-up merge round robin per
            // stream
            const double C_ = double(noc::DOOR_RD * 4 + IL_BUF * hop(streams[0].first.first));
            const double space = C_ - occ[s];
            if (space <= 1e-12) {
                continue;
            }
            double npend = 0.0;
            for (const auto& e : streams) {
                for (int64_t g : e.second) {
                    npend += pend[g][s];
                }
            }
            std::vector<std::pair<int64_t, double>> mv;
            if (npend <= space) {
                for (const auto& e : streams) {
                    for (int64_t g : e.second) {
                        mv.push_back({g, pend[g][s]});
                    }
                }
            } else {
                double avail = space;
                size_t i = 0;
                while (i < streams.size()) {
                    const int64_t y = streams[i].first.first;
                    size_t j = i;
                    while (j < streams.size() && streams[j].first.first == y) {
                        ++j;
                    }
                    std::vector<double> ins;
                    for (size_t m = i; m < j; ++m) {
                        double tp = 0.0;
                        for (int64_t g : streams[m].second) {
                            tp += pend[g][s];
                        }
                        ins.push_back(tp);
                    }
                    double north = 0.0;
                    for (size_t m = j; m < streams.size(); ++m) {
                        for (int64_t g : streams[m].second) {
                            north += pend[g][s];
                        }
                    }
                    if (j < streams.size()) {
                        ins.push_back(north);
                    }
                    std::vector<double> a(ins.size(), 0.0);
                    std::vector<size_t> act;
                    for (size_t k = 0; k < ins.size(); ++k) {
                        act.push_back(k);
                    }
                    double lft = avail;
                    while (!act.empty()) {
                        const double sh = lft / double(act.size());
                        std::vector<size_t> sat, rest;
                        for (size_t k : act) {
                            (ins[k] <= sh ? sat : rest).push_back(k);
                        }
                        if (sat.empty()) {
                            for (size_t k : act) {
                                a[k] = sh;
                            }
                            break;
                        }
                        for (size_t k : sat) {
                            a[k] = ins[k];
                            lft -= ins[k];
                        }
                        act = rest;
                    }
                    for (size_t m = i; m < j; ++m) {
                        const double tp = ins[m - i];
                        for (int64_t g : streams[m].second) {
                            mv.push_back({g, a[m - i] * pend[g][s] / tp});
                        }
                    }
                    if (j >= streams.size()) {
                        break;
                    }
                    avail = a.back();
                    i = j;
                }
            }
            for (const auto& [g, m] : mv) {
                if (m > 1e-12) {
                    pend[g][s] -= m;
                    occ[s] += m;
                    q.push_back({g, m});
                }
            }
        }
        t += dt;
        for (int64_t g = 0; g < ng; ++g) {
            if (done[g] || !started[g]) {
                continue;
            }
            if (left[g] <= 1e-6 && ptr[g] >= G.nreq[g]) {
                const int64_t k = blk[g];
                land[g][k] = t + IL_RT / 2;  // the block lands half a round trip after its last read leaves the door
                if (k + 1 >= nb) {
                    ++land_gen;
                    done[g] = true;
                    ndone += 1;
                    continue;
                }
                ++land_gen;
                blk[g] = k + 1;
                started[g] = false;
                wait[g] = *land[g][k];
            }
        }
        for (int64_t g = 0; g < ng; ++g) {
            if (done[g] || started[g]) {
                continue;
            }
            const int64_t k = blk[g];
            double ready = wait[g];
            std::optional<double> c;
            if (adv_gen != land_gen) {  // the first call since a landing: as the reference (advances the loop)
                adv_gen = land_gen;
                c = gate(g, k, land);
            } else if (gk[g] == k) {
                c = gv[g];
            } else if (miss_gen[g] != land_gen) {
                c = gate(g, k, land);
            }
            if (c) {
                gk[g] = k;
                gv[g] = *c;
            } else {
                miss_gen[g] = land_gen;
            }
            if (!c) {
                continue;
            }
            ready = ready > *c ? ready : *c;
            if (t >= ready) {
                started[g] = true;
                start[g] = ready > t - dt ? ready : t - dt;
                ptr[g] = 0;
                left[g] = il_sum(G.arr[g][k][0]) + il_sum(G.arr[g][k][1]);
            }
        }
        if (t > 1e8) {
            throw std::runtime_error("cost1d: the interleaved read's price made no progress");
        }
    }
    return land;
}

struct IlOut {
    double C_last = 0, last = 0, A0 = 0, B0 = 0;
};

// _mode1d._simulate_il (1D_ILCF=0 only; DESIGN §2.30 / §2.33): the il read (the fluid il_coupled, or under t_ilr the
// request-level il_req::Sim) coupled block by block to every group's compute and the in0 sender's chain (credits,
// DRAM read with the 3-slot prefetch, multicast, flag), in cycles. Group g's block k starts once its own block
// k - nslot1 is computed; it computes block k once in1 and the in0 flag have landed and block k - 1 is done
IlOut simulate_il(int64_t Kt, int64_t Nt, int64_t w_tb, const Cfg& cfg, double f, int64_t nb, int64_t nslot0,
                  int64_t nslot1, double t_blk, double reload, double rd0, double L0, double mc0, double fl0,
                  double cred, double iss0, double q_frac, int64_t n, bool din, double w_in0, bool own, int64_t atb,
                  int64_t n0) {
    const double fk = f * 1e3;
    const double t_blk_c = t_blk * fk, reload_c = reload * fk;
    const double rd0_c = rd0 * fk, L0_c = L0 * fk, mc0_c = mc0 * fk, fl0_c = fl0 * fk, cred_c = cred * fk;
    const double iss0_c = iss0 * fk;
    const double w_in0_c = din ? w_in0 * fk : 0.0;
    // N15 P42: the n - 1 receivers' credit atomics serialize at the sender (ATOM_TGT each) and its block's pages land
    // one flit per cycle into its NIU (r_land); both share the sender's NIU (DESIGN §2.18 N15)
    const double a_cred_c = double(std::max<int64_t>(0, n - 1)) * noc::ATOM_TGT;
    const double r_land_c = double(n0 * noc::flits(double(atb)));
    const double slow_mc = C::MC_RESP_SLOW;
    const double R = il_rate(*cfg.geo, Nt, cfg.pcn, w_tb, Kt, f);
    const IlGroups G = il_groups(*cfg.geo, Nt, cfg.pcn, w_tb, Kt, cfg.ibw);
    const int64_t ng = int64_t(G.keys.size());
    std::vector<std::vector<std::optional<double>>> Ce(ng, std::vector<std::optional<double>>(nb));
    std::vector<double> A, Aown;
    std::map<int64_t, double> Cs, rd_end0;
    std::vector<std::pair<double, double>> crw;
    // IBW: the sender's core starts at its launch phase; block 0's credits come as the receivers launch: the last one
    // leaves IL_SKEW after the first (one receiver's credit after it: cred less the other n - 2 serialized atomics)
    double risc0 = G.ph[G.sg], stream0 = G.ph[G.sg], Aprev = 0.0;
    const double cred1_c = cred_c - noc::ATOM_TGT * double(std::max<int64_t>(0, n - 2));
    std::vector<int64_t> nxt(ng, 0);
    auto in0_read = [&](double t) {
        const double done = std::max(t + L0_c, stream0) + rd0_c + w_in0_c;
        const double r0 = done - rd0_c;
        double busy = 0.0;
        for (size_t i = crw.size() > 2 ? crw.size() - 2 : 0; i < crw.size(); ++i) {
            busy += std::min(a_cred_c, std::max(0.0, crw[i].second - std::max(crw[i].first, r0)));
        }
        const double e = r0 + r_land_c + busy;
        return e > done ? e : done;
    };
    auto A_of = [&](int64_t k) -> bool {  // computes A[k] (k == A.size()); false: not known yet
        double slot_free = NEG, own_free = NEG;
        if (k >= nslot0) {
            for (int64_t g = 0; g < ng; ++g) {
                if (!Ce[g][k - nslot0]) {
                    return false;
                }
                slot_free = *Ce[g][k - nslot0] > slot_free ? *Ce[g][k - nslot0] : slot_free;
            }
            if (own) {
                const auto it = Cs.find(k - nslot0);
                if (it == Cs.end()) {
                    return false;
                }
                own_free = it->second;
            } else {
                own_free = slot_free;
            }
        }
        double ready = std::max(Aprev, slot_free) + cred_c;
        if (k == 0) {
            ready = std::max(ready, IL_SKEW + cred1_c);
        }
        double t = std::max(risc0, own_free);
        crw.emplace_back(ready - a_cred_c, ready);
        if (!rd_end0.contains(k)) {
            const double done = in0_read(t);
            stream0 = rd_end0[k] = done;
            t = std::max(t + iss0_c, done - q_frac * rd0_c);
        }
        double slow = 1.0;
        const int64_t kn = k + 1 - nslot0;
        if (nslot0 > 2 && k + 1 < nb) {
            std::optional<double> cn;
            if (kn < 0) {
                cn = NEG;
            } else if (own) {
                const auto it = Cs.find(kn);
                if (it != Cs.end()) {
                    cn = it->second;
                }
            } else {
                double v = NEG;
                bool all = true;
                for (int64_t g = 0; g < ng; ++g) {
                    if (!Ce[g][kn]) {
                        all = false;
                        break;
                    }
                    v = *Ce[g][kn] > v ? *Ce[g][kn] : v;
                }
                if (all) {
                    cn = v;
                }
            }
            if (cn && *cn <= t) {
                const double done = in0_read(t);
                stream0 = rd_end0[k + 1] = done;
                t = std::max(t + iss0_c, done - q_frac * rd0_c);
                slow = slow_mc;
            }
        }
        t = std::max({t, rd_end0.at(k), ready});
        t += mc0_c * slow;
        const double a = t + fl0_c;
        Aprev = a;
        risc0 = t;
        A.push_back(a);
        Aown.push_back(t);
        return true;
    };
    // every group's compute as far as its landings (L(g, k): block k of class g, nullopt until known) and the in0
    // flags allow, in block order
    auto advance_by = [&](auto&& L) {
        bool prog = true;
        while (prog) {
            prog = false;
            for (int64_t g = 0; g < ng; ++g) {
                const int64_t k = nxt[g];
                if (k >= nb) {
                    continue;
                }
                const std::optional<double> lk = L(g, k);
                if (!lk) {
                    continue;
                }
                if (k > int64_t(A.size())) {
                    continue;
                }
                if (k == int64_t(A.size()) && !A_of(k)) {
                    continue;
                }
                const double a = A[k];
                const double prev = k > 0 ? *Ce[g][k - 1] : 0.0;
                const double tail = k == nb - 1 ? reload_c : 0.0;
                Ce[g][k] = std::max({prev, a, *lk}) + t_blk_c + tail;
                if (g == G.sg) {
                    const auto it = Cs.find(k - 1);
                    const double cp = it != Cs.end() ? it->second : 0.0;
                    Cs[k] = std::max({cp, Aown[k], *lk}) + t_blk_c + tail;
                }
                nxt[g] = k + 1;
                prog = true;
            }
        }
    };
    IlOut o;
    if (IlReqCtx* q = t_ilr) {
        // IBW round 11: the request-level read (il_req.hpp) in place of il_coupled, same coupled loop
        if (q->bound_only) {  // the whole-run capacity bound: the read's (every door, every response link; the layout's
                              // load, per thread memo) + one block; the compute chain
            using LK = std::tuple<Geo, int64_t, int64_t, int64_t, int64_t>;
            thread_local std::map<LK, il_req::Load> loads;
            const LK key{*cfg.geo, Nt, int64_t(cfg.pcn), w_tb, Kt};
            auto it = loads.find(key);
            if (it == loads.end()) {
                it = loads.emplace(key, il_req::layout_load(il_readers(*cfg.geo, Nt, cfg.pcn, w_tb).rd, Kt, Nt)).first;
            }
            const double rb = il_req::load_bound(it->second, w_tb, f, noc::CH_GBPS);
            const double lb = std::max(rb + t_blk_c, double(nb) * t_blk_c + reload_c);
            q->lb = q->T_of(lb / fk);
            q->aborted = true;
            return o;
        }
        il_req::Params prm;
        prm.door_gbps = noc::CH_GBPS;
        prm.rt = IL_RT;
        prm.iss0 = IL_ISS0;
        prm.iss = IL_ISS;
        prm.door_rd = int(noc::DOOR_RD);
        prm.buf = IL_BUF;
        prm.nph = int(IL_NPH);
        il_req::Sim S(il_readers(*cfg.geo, Nt, cfg.pcn, w_tb).rd, G.keys, G.ph, Kt, Nt, cfg.ibw, w_tb, f, prm);
        auto landS = [&](int64_t g, int64_t k) -> std::optional<double> {
            const double v = S.land[size_t(g)][size_t(k)];
            if (std::isnan(v)) {
                return std::nullopt;
            }
            return v;
        };
        auto adv = [&] { advance_by(landS); };
        S.gate_fn = [&](int g, int k) -> std::optional<double> {
            adv();
            if (k < nslot1) {
                return 0.0;
            }
            return Ce[g][k - nslot1];
        };
        if (q->best) {
            // a hard bound on C_last from the state at t (cycles): the read's last response (no read leaves its channel,
            // no response crosses a link, faster) + one block; every group's known compute + its remaining blocks
            S.abort_fn = [&](double t) {
                adv();
                double lb = S.read_bound(t) + t_blk_c;
                for (int64_t g = 0; g < ng; ++g) {
                    const int64_t k = nxt[g];
                    if (k >= nb) {
                        lb = std::max(lb, *Ce[g][nb - 1]);
                        continue;
                    }
                    double base = k > 0 ? *Ce[g][k - 1] : 0.0;
                    if (!landS(g, k)) {  // its block k has not landed: it lands after now
                        base = std::max(base, t);
                    }
                    lb = std::max(lb, base + double(nb - k) * t_blk_c + reload_c);
                }
                return q->T_of(lb / fk) > q->limit();
            };
        }
        if (!S.run()) {  // abandoned (or no progress: priced out)
            q->aborted = true;
            return o;
        }
        adv();
        double C_last = NEG, last = NEG, B0 = NEG;
        for (int64_t g = 0; g < ng; ++g) {
            C_last = *Ce[g][nb - 1] > C_last ? *Ce[g][nb - 1] : C_last;
            const double lv = *landS(g, nb - 1);
            last = lv > last ? lv : last;
            B0 = std::max(B0, *landS(g, 0));
        }
        o.C_last = C_last / fk;
        o.last = last / fk;
        o.A0 = A[0] / fk;
        o.B0 = B0 / fk;
        return o;
    }
    auto advance = [&](const std::vector<std::vector<std::optional<double>>>& land) {
        advance_by([&](int64_t g, int64_t k) { return land[g][k]; });
    };
    auto gate = [&](int64_t g, int64_t k, const std::vector<std::vector<std::optional<double>>>& land)
        -> std::optional<double> {
        advance(land);
        if (k < nslot1) {
            return 0.0;
        }
        return Ce[g][k - nslot1];
    };
    const auto land = il_coupled(G, Kt, Nt, nb, w_tb, R, gate);
    advance(land);
    double C_last = NEG, last = NEG, B0 = NEG;
    for (int64_t g = 0; g < ng; ++g) {
        C_last = *Ce[g][nb - 1] > C_last ? *Ce[g][nb - 1] : C_last;
        last = *land[g][nb - 1] > last ? *land[g][nb - 1] : last;
        B0 = std::max(B0, *land[g][0]);
    }
    o.C_last = C_last / fk;
    o.last = last / fk;
    o.A0 = A[0] / fk;
    o.B0 = B0 / fk;
    return o;
}

// CMO (DESIGN.md 2.32, _mode1d.blk_fixed_cycles): the 1D compute's cycles per K block beyond its subblocks: c_blk (the
// drain and restart) and, with L1 accumulation (nb > 2; 1D runs without AMM_FASTBLK), the partials handshake's pops
// beyond the drain window
double blk_fixed_cycles(const std::string& dtype, int64_t Mt, int64_t pcn, int64_t sh, int64_t sw, const std::string& fid,
                        int64_t w_tb, int64_t ibw, int64_t nb, bool dst16, bool mmb = false, int64_t tw = 32) {
    const double hs =
        nb > 2 ? c2::handshake_cycles(dtype, sh, sw, fid, uint32_t(w_tb), ibw, (Mt / sh) * (pcn / sw), dst16, mmb, tw)
               : 0.0;
    return c2::c_blk(sh * sw, 0, false) + hs;
}

}  // namespace

namespace {
// P8 debug hook 1D_SIM=1: the 1D strip estimate by the block loop instead of the closed form (A / B only; read once per
// debug::set generation, per thread)
// Debug hook 1D_SIM (_debug.py): "1" selects the block loop; default the closed form (DESIGN §2.39 step a2)
// PLN3 (DESIGN.md 2.61): the straddled banks' block boundary in the strip read's period. Debug hook 1D_STRAD=0: off
// (A / B only)
bool strad_enabled() { return debug::get_or("1D_STRAD", "1") != "0"; }

bool sim_1d() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("1D_SIM", "") == "1";
        gen = g;
    }
    return on;
}
}  // namespace

// ------------------------------------------------------------------------------------------------------- simulate
std::pair<double, Terms> simulate(int64_t Mt, int64_t Kt, int64_t Nt, int64_t w_tb, const std::string& fid,
                                  const Cfg& cfg, Io io, double f, const std::string& dtype_in, const Segs& segs,
                                  double act_cyc) {
    const int64_t pcn = cfg.pcn, ibw = cfg.ibw, sh = cfg.sh, sw = cfg.sw;
    const int64_t n = cdiv(Nt, pcn);
    const auto [gx, gy] = cfg.bbox ? *cfg.bbox : bbox(n);
    const int64_t nbox = int64_t(gx) * gy;
    const int64_t nb = Kt / ibw;
    const int64_t nslot0 = cfg.nslot0, nslot1 = cfg.nslot1;
    const bool din = io.din, dout = io.dout;
    const double fk = f * 1e3;
    const std::string dtype = dtype_in.empty() ? c2::tb_name(w_tb) : dtype_in;
    const bool has_geo = cfg.geo.has_value() && !cfg.w_interleaved;

    // ---- in0: one sender, Mt x ibw 2 KB pages per block, linked multicast into the bounding box (NoC1)
    const int64_t n0 = in0_pages(cfg, Mt, ibw);  // (PK: th-row pages)
    const int64_t atb = in0_pb(cfg);  // activation bytes per page (NAT: the input's dtype; PK: a th-row page)
    const int64_t B0 = n0 * atb;
    const int64_t Bmc = in0_mc_bytes(cfg, Mt, ibw);  // the multicast's bytes (B0 unless PK)
    const int64_t Mr = in0_rows(cfg, Mt);
    // KRN RD1_SPLIT; FAB: the dedicated sender (cfg.ded) reads its pages whole on NoC0
    const bool ded = cfg.ded && din;
    const double k0 = (din && rd1_split() && !rd1_in0n0() && !ded) ? double(rd1_pieces(double(atb))) : 1.0;
    const double effr0 = k0 > 1.0 ? req_eff(std::min<double>(double(atb), RD1_MAX)) / req_eff(double(atb)) : 1.0;
    double r0, L0;
    if (din) {
        // the sender's page rate: its issue loop (one page per in0_page_cyc cycles), capped by the 8 channels at
        // CH_PG_GBPS x the block's bank balance (see C)
        const double bal = c2::in0_bank_balance(Mr, Kt, ibw, nb);
        // KRN RD1_SPLIT: the in0 sender reads on NoC1: a page in rd1_pieces(atb) <= 1 KiB commands (issue each, the
        // channel at the smaller request's efficiency)
        r0 = std::min(double(atb) * f / (in0_page_cyc(cfg) * rd1_iss(k0, in0_page_cyc(cfg))),
                      8 * C::CH_PG_GBPS * bal * effr0);  // GB/s
        L0 = noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, f);  // PIN-1 (DESIGN.md 2.48): at the clock f
    } else {
        r0 = double(atb) * f / in0_l1_page_cyc(cfg);
        L0 = noc::at_clock_us(C::L_PAGE_L1, 0.0, f);
    }
    const double rd0 = double(B0) / (r0 * 1e3);  // the block's in0 read after its first response (us)
    // hops the multicast reserves: the box's span from the SE corner (translated columns, MEAS_dm s3), else H_WRONG
    // FAB: the dedicated sender sits one row below the SE corner: one hop more, every box core a destination and
    // every slice core a receiver (n credits)
    const double H = ded ? double(span_hops(gx, gy) + 1) : (cfg.corner ? double(span_hops(gx, gy)) : C::H_WRONG);
    const int64_t nmc = ded ? nbox : nbox - 1, nrx = ded ? n : n - 1;
    const int64_t B1 = ibw * pcn * w_tb;
    // FIT2 (DESIGN §2.48): the receiver-port law (N6-N8 probes P5h / P5i: a multicast whose receivers take a
    // link-shared read-response stream lands at S = 1 + 0.5 f of its data time, f the share of its time the stream's
    // packets interleave; 1.43-1.53 at full overlap, single uncontended flows 1.00): per 16 KB packet 0.5 x its 256 data
    // flit cycles x f, f = min(1, B1 / B0) (the block's strip bytes against the multicast's, both landing at one port),
    // when two or more readers share the doors' response links (n >= 2)
    const double x2s = n >= 2 ? 0.5 * (16384.0 / C::LINK_B_CLK) * std::min(1.0, double(B1) / double(Bmc)) : 0.0;
    // multicast into the box's nbox - 1 receivers, and the flag after it (cost2d mcast_us / flag_us: NoC link and
    // path-reservation terms, DESIGN §2.4 / §2.18)
    const double mc0 = c2::mcast_us(double(Bmc), nmc, H, f, x2s);
    const double fl0 = c2::flag_us(H, f);
    // the receivers' credit chain: n - 1 atomic increments serialized at the sender, when the last lands, less the
    // flag's own trip (noc::credit_chain, ATOM_TGT 10.3 each; N14 stamps 1.07 k priced vs 1.15 k, DESIGN §2.18 N14)
    const double cred = (noc::credit_chain(double(std::max<int64_t>(0, nrx)), H) - noc::lat_oneway(H)) / fk;
    const double q_frac = std::min(1.0, C::Q_RD / double(std::max<int64_t>(1, n0)));
    // the sender RISC's issue per block: C_ISS0_BLK + pages x C_ISS0_PG (MEAS_dm s16 form 106 + 34 / page)
    // FAB (ded): RISCV_0's issue (the same per-block and per-page loop, in0d_rd.cpp); its multicasting RISCV_1 sees each
    // landed block after one poll of the landed count (C_ISS_FLOOR, in the chain below)
    double iss0 = in0_iss_cyc(cfg, n0, k0) / fk;  // (PK: its measured issue)
    const double ded_h = ded ? noc::C_ISS_FLOOR / fk : 0.0;
    const bool own = C::IN0_OWNSLOT;

    // ---- in1: every core reads its own pcn columns (one request per K row per segment), barrier per block (NoC0)
    // act_b: the block's DRAM activation bytes on the busiest channel (8 channels x the bank balance; [A] even spread,
    // register _mode1d:360), which the strip read shares
    const double act_b = din ? double(B0) / (8 * c2::in0_bank_balance(Mr, Kt, ibw, nb)) / effr0 : 0.0;
    std::optional<double> req1;
    // the strip request time: cost2d in1_req_us (C_REQ1_ALONE + the in0 page's mean residual service at the in0
    // stream's rate, here the lower of the read rate and the compute's consumption rate) (N2, DESIGN §2.18)
    if (NOC1D && C::IN1_CH_SHARE) {
        const double tb_ =
            (double(Mt * pcn * ibw) * c2::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, cfg.dst16, cfg.mmb, cfg.th, cfg.tw) +
             blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg.dst16, cfg.mmb, cfg.tw)) /
            fk;
        req1 = c2::in1_req_us(f, din ? std::min(r0, double(B0) / (tb_ * 1e3)) : 0.0, double(atb));
    }
    double rd1x = 0.0;  // PLN3 (DESIGN.md 2.61): the busiest straddled bank's door time (us), 0 if none
    auto [rd1c, rd1ch, nreq1] = in1_block_us(cfg, pcn, n, Nt, ibw, w_tb, segs, f, act_b, req1, false,
                                             strad_enabled() ? &rd1x : nullptr);
    if (has_geo) {  // request head-of-line wait on the slowest reader's path
        rd1c += strip_hol_cyc(*cfg.geo, Nt, pcn, w_tb, segs, cfg.place, cfg.corner, ibw) / fk;
    }
    const double rd1 = std::max(rd1c, rd1ch);
    const double L1 = noc::at_clock_us(C::L_RD_IN1, noc::G_DOOR_NS, f);  // PIN-1 (DESIGN.md 2.48)
    double steal = 0.0;
    if (nslot1 > 2 && has_geo) {  // N12: the read-ahead steal, only with 3 in1 slots (us per block)
        steal = rd1ch * readahead_steal(*cfg.geo, Nt, pcn, w_tb, segs, cfg.place, cfg.corner);
    }
    const double iss1 = (C::C_ISS1_BLK + double(nreq1) * C::C_ISS1_REQ) / fk;  // the strip reader's issue per block
    if (din && rd1_in0n0() && !ded) {
        // KRN RD1_IN0N0: the in0 pages' issuing RISC also issues the sender core's in1 block (il: IL_ISS0 + IL_ISS per
        // request of its pcn columns; else the strip reader's iss1), and RISCV_1 sees the pushed block after one CB poll
        // (a loop at the poll floor, C_ISS_FLOOR)
        const double iss_w = debug::get_or("RD1_IN0N0", "0") == "2" ? 0.0
                             : il_applies(cfg)                        ? IL_ISS0 + IL_ISS * double(ibw * pcn)
                                                                      : iss1 * fk;
        iss0 += (iss_w + noc::C_ISS_FLOOR) / fk;
    }
    const double w_in0 = din ? in0_door_wait(cfg, Nt, pcn, w_tb, segs, f) / fk : 0.0;  // N15 P40

    // ---- compute (CMO, DESIGN.md 2.32: per subblock the slower of math and the pack thread; per block c_blk plus the
    // partials handshake's exposed pops)
    const double cyc = c2::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, cfg.dst16, cfg.mmb, cfg.th, cfg.tw);
    const double cblk = blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg.dst16, cfg.mmb, cfg.tw);
    // a block: Mt x pcn x ibw tile pairs at cyc each (cost2d eff_pair_cycles) + c_blk / handshake + C_NOCW (FITTED, C)
    // FIT4 (1D_BLKMAX=1, held): the 2D form's twin (mm2d_compute): the fixed work in the unpack thread's slack
    const double t_blk = (c2::blk_compute_cycles(dtype, Mt * pcn * ibw, cyc, sh, sw, fid, uint32_t(w_tb), ibw, cfg.dst16,
                                                 cfg.mmb, cblk + C::C_NOCW, debug::get_or("1D_BLKMAX", "") == "1", cfg.th,
                                                 cfg.tw) +
                          (cfg.tra ? cost2d::tra_pass_cycles(double(Mt * ibw)) : 0.0)) / fk;  // NAT-4: transpose_a
    // the last block's partials reload (L1 accumulation, nb >= 2): cost2d reload_cycles, paid once
    const double rl_cyc = nb >= 2 ? c2::reload_cycles(Mt * pcn, cfg.dst16) : 0.0;
    const double reload = rl_cyc / fk;
    // NAT20 (DESIGN.md 2.82 "Price"): a row-major output's units are the last block's subblock rows (nsc1 subblocks,
    // then the row's untilize, rm_u1, on the compute pipeline), as cost2d's simple_span
    const int64_t nsub = cfg.rm ? Mt / sh : (Mt / sh) * (pcn / sw);
    const double nsc1 = cfg.rm ? double(pcn / sw) : 1.0;
    const double rm_u1 = cfg.rm ? cost2d::rm_untilize_cycles(pcn, sh, cfg.osc() <= 1.0 && pcn >= 2 && (sh == 1 || sw == pcn),
                                                             true) / fk
                                : 0.0;
    // FIT4 (DESIGN.md 2.48, FIT2-4): transpose_a's pass needs in0 only. mm2d_compute (AMM_IN0_TR) transposes block k's
    // in0 (C_TR0) before it waits for in1 (C_WAIT1), so block k ends at max(in0 delivered (and block k - 1 done) +
    // t_blk, in1 delivered + t_mm), t_mm = t_blk less the pass (the kernel's order, K). 291308 / 291392 zones (tra_m32
    // prep): after the last in1 landing 1.03 k (pcn 1 ibw 16) / 1.18 k (pcn 2 ibw 8) cycles to the compute's end,
    // t_mm + reload 0.92 / 1.15 k; t_blk + reload 1.99 / 1.74 k. Debug hook 1D_TRAOV=0: the block from the later of
    // both (A / B only)
    const double t_tra = (cfg.tra && traov_enabled()) ? cost2d::tra_pass_cycles(double(Mt * ibw)) / fk : 0.0;
    const double t_mm = t_blk - t_tra;

    // ---- output: each core writes its subblocks of the last block, one in flight (span_of: the kernel span from the
    // last block's compute end and the last landing; IBW round 11: also the request read's bound on T)
    const double osc = cfg.osc();
    const auto wdc = out_writer(Mt, Nt, double(sh * sw) * osc, osc, dout, n, &cfg, &segs, w_tb, f);
    // NAT20: a row-major output: the writer's issue per subblock row and the row segments' busiest door (every core
    // writes the same rows: one DRAM-row region)
    const double w = cfg.rm ? double(sh) * cost2d::rm_row_issue_cycles(cost2d::rm_runs(pcn, cfg.rm_wb)) / fk : wdc.first / fk;
    const double door_cyc =
        cfg.rm ? (dout ? cost2d::rm_door_rows_cycles(Mt * 32, Nt, pcn, 2.0 * osc, 1, f, cfg.rm_wb > 1) : 0.0) : wdc.second;
    const double p_act = nsc1 * (double(sh * sw) * hw::act_pack_part(act_cyc) / fk +
                                 (cfg.bias ? cost2d::bias_sub_cycles(double(sh * sw)) / fk : 0.0));  // NAT: + the bias pass
    // NAT12: a math-thread epilogue (hw::act_cyc_arg < 0) holds the math thread per final subblock (per_sub below)
    const double mth1 = nsc1 * double(sh * sw) * hw::act_math_part(act_cyc) / fk;
    // PLN2 (DESIGN.md 2.54, PLN-2): the fused bias read. mm2d_in1_sender_writer (SKIP_MCAST) reads the core's pcn bias
    // tiles after its K loop, on the in1 RISC that then writes the output: pcn page issues (C_ISS1_REQ) and one lone
    // DRAM page's round trip (L_PAGE_DRAM, its fixed part at the clock as L0), from the core's last in1 landing. The
    // compute's first bias pass (mm2d_compute: cb_wait_front(bias) at the last block's first subblock) waits for it,
    // and the writer starts after it
    const double bias_lat =
        cfg.bias ? double(pcn) * C::C_ISS1_REQ / fk + noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, f) : 0.0;
    // KRN (DESIGN.md 2.41): a DRAM output goes posted; the writer's closing step is the fence in place of the last
    // subblock's ack round trip. KRN7 (DESIGN.md 2.41 "fence-early, priced"): the writer's fence is priced both ways and
    // the cheaper is the program's (Terms::fence_early; the debug hook FENCE_EARLY forces one). Flush-first: after the
    // last subblock's writes, one read per bank the core wrote (min(8, Mt pcn)): noc::fence_cyc. Fence-early
    // (amm_out_r1.h): the early round (the banks written before the last subblock, fe_nb0) is issued before the writer
    // waits for the last subblock, on the writer's chain (noc::fence_early_round_cyc, stamped), hidden only by that
    // wait; after the last subblock's writes only its pages' banks (last_h x last_w, <= 8) are read: noc::fence_cyc
    const int64_t l_h = Mt - ((Mt - 1) / std::max<int64_t>(sh, 1)) * sh;
    const int64_t l_w = pcn - ((pcn - 1) / std::max<int64_t>(sw, 1)) * sw;
    const bool fe_any = dout && out_posted();
    const int fe_nb0 = int(std::min<int64_t>(8, std::max<int64_t>(0, Mt * pcn - l_h * l_w)));
    const double fe_round = noc::fence_early_round_cyc(fe_nb0);
    const double rtt_ff = !dout ? C::RTT_W_L1_CYC
                                : (out_posted() ? noc::fence_cyc(int(std::min<int64_t>(8, Mt * pcn))) : C::RTT_W_DRAM_CYC);
    const double rtt_fe = noc::fence_cyc(int(std::min<int64_t>(8, std::max<int64_t>(1, l_h * l_w))));
    const FenceEarly fe_mode = fence_early_mode();
    // the arm the sub-prices use before the pick (the il T_of closure): forced, else fence-early (the usual pick)
    bool fe = fe_any && fe_mode != FenceEarly::Off;
    auto rtt_of = [&](bool e) { return e ? rtt_fe : rtt_ff; };
    // FIT-3 (3): a posted DRAM output's closing step after the last subblock's writes, in series with them: the fence
    // round from cold (fence-early: the closing issue() over the last subblock's banks; flush-first: finish() over every
    // bank written; FIT-1: the same once-per-program round, noc::fence_early_round_cyc) and the last read's round trip
    const bool f3w = fit3_enabled() && fe_any;
    auto f3_tail = [&](bool e) {
        return e ? noc::fence_early_round_cyc(int(std::min<int64_t>(8, std::max<int64_t>(1, l_h * l_w)))) +
                       noc::fence_cyc(0)
                 : noc::fence_early_round_cyc(int(std::min<int64_t>(8, Mt * pcn))) + noc::fence_cyc(0);
    };
    // when the doors' write pace binds, the last fence read waits at its door behind the writes: the fence ends that
    // read's service and its response's trip after the door's last write (the round trip less the request's one-way
    // trip, half the torus round trip)
    const double f3_door_back = noc::fence_cyc(0) - noc::lat_oneway(double(noc::FENCE_RT_HOPS) / 2.0);
    // the kernel span from the last block's compute end: each subblock of the last block is packed at its share of the
    // block (+ the epilogue p_act) and written one at a time (w each); the DRAM doors' paced phase from the first
    // packed subblock; the closing ack one write round trip after the last subblock (rtt + C_WPG per page). Summed
    // along the writer's chain, maxed against the door pace (both bound the same writes)
    // KRN7: fence-early's early round sits on the writer's chain just before its wait for the last subblock
    auto span_of = [&](double C_last, double r1v, std::optional<bool> fe_arm = std::nullopt) {
        const bool e = fe_arm.value_or(fe);
        const double last_start = C_last - t_blk - reload;
        const double per_sub = (t_blk + reload) / double(nsub) + mth1 + rm_u1;
        const double b_rdy = cfg.bias ? r1v + bias_lat : NEG;  // PLN2 (PLN-2): the bias tiles landed
        double wr = std::max({r1v, b_rdy, last_start});
        double avail = last_start;
        std::optional<double> first;
        for (int64_t j = 0; j < nsub; ++j) {
            avail = std::max({avail, last_start + double(j + 1) * per_sub, j == 0 ? b_rdy : NEG}) + p_act;
            if (!first) {
                first = avail;
            }
            if (e && j == nsub - 1) {
                wr += fe_round / fk;
            }
            wr = std::max(wr, avail) + w;
        }
        if (f3w) {  // FIT-3 (3)
            wr += f3_tail(e) / fk;
            if (door_cyc != 0.0) {
                wr = std::max(wr, *first + (door_cyc + f3_door_back) / fk);
            }
            return std::max({wr, C_last, avail});
        }
        if (door_cyc != 0.0) {  // the DRAM doors' write service from the first packed subblock on
            wr = std::max(wr, *first + door_cyc / fk);
        }
        wr = std::max(wr, avail + (rtt_of(e) + C::C_WPG * double(sh) * double(sw) * osc) / fk);
        return std::max({wr, C_last, avail});
    };

    // NTP (DESIGN.md 2.30): the in-place interleaved weight's read by row groups and the request-merge rule
    const bool ilq = il_applies(cfg);
    std::optional<IlOut> ilo;
    double il_T1 = -1.0;  // DBK (a): one reader block (us) when in1 block k + 1 follows in0 block k's delivery; < 0: no
    double il_blk = 0.0;  // FIT6: one il block's read at the doors (Rb / nb, us), the dedicated sender's queue ahead
    double il_rq = 0.0;   // TINY13: the widest il reader's reads per block (ILCF2's rq_blk)
    if (ilq && t_ilr) {  // IBW round 11: T from the last block's compute end (the last landing at 0: a lower bound)
        IlReqCtx* q = t_ilr;
        q->T_of = [&, q](double C_last) {
            const double per = period1d(span_of(C_last, 0.0) + pre_1d_cyc() / fk, uint32_t(n), f);  // FIT-3 (1), 3b
            return q->disp_bin > per ? q->disp_bin : per;
        };
    }
    if (ilq && il_cf_enabled()) {
        // ILCF2: the read's bottleneck R (the busiest response link's packets x FL, the busiest door's reads x its
        // channel time per read, the door's DOOR_RD slots each held DOOR_LAT + FL), from the first request's issue and
        // round trip; each reader's own chain (block issue + round trip, nb blocks); then the last block's compute, or
        // the compute chain (cycles)
        // BLK-1: the page map (trb: [N, K], its TRB8 reads of q tiles) and the cross reads (ILNOC1; for trb only with
        // TRB8's strips: mode1d_program's xpair)
        const IlMap im = il_map(cfg);
        const bool xnoc1 = il_noc1_enabled() && (!cfg.trb || cfg.trb8 != 0);
        const IlLoad& ld = il_load(*cfg.geo, Nt, pcn, w_tb, Kt, xnoc1, im);
        const int64_t rd_b = im.q ? im.q * w_tb : w_tb;              // bytes per read
        const int64_t rq_blk = im.q ? 8 * ld.ncmax : ibw * ld.ncmax;  // the widest reader's reads per block
        // (the door channel's time per read: rd_b bytes at CH_GBPS / g B per cycle, in rb_at / stv_at below)
        const double FLc = double(rd_b / 64 + 1);  // flits per response packet (64 B flits + the header)
        const double nbmax = *std::max_element(ld.bank.begin(), ld.bank.end());
        // R: three hard bounds on the read, maxed: the busiest response link's packets x FL cycles each; the busiest
        // door's reads x its channel time; the door slot loop: DOOR_RD slots, each held from accept until the response
        // tail leaves (door_lat + FL), so at most DOOR_RD reads per (door_lat + FL) (DESIGN §2.33 round 12 / 13).
        // door_lat = IL_RT - 29 HOP - DELIVER = 162: FITTED in effect. PRV-10 (DESIGN §2.42): 285773 measured DOOR_LAT
        // = 144 and a door serving 64 B reads every 15.77 cycles, faster than 8 x (144 + 2) allows, so the unloaded
        // loop is no bound; 162 stands in for a door's slots held longer while its responses wait on a shared link
        // (§4 PRV-1). PRVA (§2.44): the measured door floor is the default (1D_ILDOOR=0: the 162 loop, A / B only).
        const double door_lat = IL_RT - 29.0 * il_req::HOP - il_req::DELIVER;
        const double third = il_door_measured() ? nbmax * noc::door_read_floor(double(rd_b))
                                                : nbmax * (door_lat + FLc) / double(noc::DOOR_RD);
        // (KRN RD1_IL / IL_DOORSLOT reprice it below; rb_at: the same bounds at a clock g, for il_starve's envelope)
        const auto rb_plain = [&](double g) {
            return std::max({ld.link * FLc, nbmax * (double(rd_b) / (noc::CH_GBPS / g)), third});
        };
        double Rb = rb_plain(f);
        std::function<double(double)> rb_at = rb_plain;
        // each reader's own chain: nb blocks of (block issue IL_ISS0 + IL_ISS per request of the widest reader + one
        // round trip); a second lower bound on the read end (round 13)
        // DOOR5 (2.94): AMM_IL_CAP's chunks (tile reads): a read barrier every il_cap() reads, one more round trip each
        const int64_t capr = (!cfg.trb && im.q == 0) ? int64_t(il_cap()) : 0;
        const double xrt = capr > 0 && rq_blk > capr ? double((rq_blk + capr - 1) / capr - 1) * IL_RT : 0.0;
        double chain = double(nb) * (IL_ISS0 + IL_ISS * double(rq_blk) + IL_RT + xrt);
        // KRN study hook IL_DOORSLOT=1: DOOR_RD slots per door (each NIU its own), not pooled per bank
        // FAB: under the fabric bit per door (each door's NIU holds its own DOOR_RD read slots: the split cross tiles
        // load the NoC1 door's slots, not the bank's NoC0 door's)
        const bool per_door = debug::get_or("IL_DOORSLOT", fabric_bit() ? "1" : "0") == "1";
        if (rd1_il_split() || per_door || ded) {
            // KRN RD1_IL: the same three bounds over the split requests (the busiest link in flits; per bank its
            // channel time plus REQ_A_RD per extra request; its door slots, each request held door_lat + its own
            // flits) and the reader chain with its split pieces (each further piece at RD1_WS cycles when set, else a
            // full IL_ISS)
            rb_at = [&](double g) {
                double slot = 0.0, ch = 0.0;
                // KRN RD1_IN0N0: the in0 pages now reach every bank's NoC0 door (the busiest bank's share of Mt x Kt
                // pages)
                const double q0 = (din && (rd1_in0n0() || ded))  // (FAB ded: its pages at the NoC0 doors)
                                      ? double(Mr * Kt) / (8.0 * c2::in0_bank_balance(Mr, Kt, ibw, nb)) : 0.0;
                const double q0f = q0 * double(atb / 64 + 1);
                // the cross tile's two pieces (RD1_IL), for the measured door floor
                const bool xh = rd1_il_split() && w_tb > int64_t(RD1_MAX) && debug::get_or("RD1_ILX", "1") != "0";
                const double xp1 = rd1_il_half() ? double(w_tb / 2) : double(RD1_MAX), xp2 = double(w_tb) - xp1;
                // a door's time per read of p bytes: the measured floor (PRV-10), or its bytes at the channel rate
                const auto dr = [&](double p) { return std::max(noc::door_read_floor(p), p / (noc::CH_GBPS / g)); };
                for (size_t b = 0; b < 8; ++b) {
                    if (per_door && il_door_measured()) {
                        // 1D_ILDOOR=1 with IL_DOORSLOT: per door its reads at the measured floor by size (PRV-10)
                        const double t0 = ld.nreq[b] - ld.nreq1[b], t1 = xh ? ld.nreq1[b] / 2.0 : ld.nreq1[b];
                        slot = std::max({slot, t0 * dr(double(w_tb)) + q0 * dr(double(atb)),
                                         xh ? t1 * (dr(xp1) + dr(xp2)) : t1 * dr(double(w_tb))});
                    } else if (per_door) {
                        const double r0 = ld.nreq[b] - ld.nreq1[b] + q0, f0 = ld.nfl[b] - ld.nfl1[b] + q0f;
                        slot = std::max({slot, (r0 * door_lat + f0) / double(noc::DOOR_RD),
                                         (ld.nreq1[b] * door_lat + ld.nfl1[b]) / double(noc::DOOR_RD)});
                    } else {
                        slot = std::max(slot, ((ld.nreq[b] + q0) * door_lat + ld.nfl[b] + q0f) / double(noc::DOOR_RD));
                    }
                    // REQ_A_RD 0.5 per extra request (MEAS_dm s10.6, §2.25)
                    ch = std::max(ch, ld.bank[b] * (double(rd_b) / (noc::CH_GBPS / g)) +
                                          (ld.nreq[b] - ld.bank[b]) * 0.5);
                }
                return std::max({ld.link_fl, ch, slot});
            };
            Rb = rb_at(f);
            const double ws = rd1_ws() >= 0.0 ? rd1_ws() : IL_ISS;
            double row = 0.0;
            for (const auto& [cols, xs] : ld.rrow) {
                row = std::max(row, IL_ISS * cols + ws * xs);
            }
            chain = double(nb) * (IL_ISS0 + double(ibw) * row + IL_RT);
        }
        // DBK (a): T1 = one reader block, only where a reader reads a cross bank on NoC1 and the order is 0 or 1. PRVA:
        // the latest row's block lands no earlier than the busiest door's whole block after the first issue and round
        // trip (the door serves the block's requests in merge order; that row's are last)
        if (ld.xr && il_order(nslot0) < 2 && il_a_enabled()) {
            const double t1 = IL_ISS0 + IL_ISS * double(rq_blk) + IL_RT + xrt;
            il_T1 = (il_late_enabled() ? std::max(t1, IL_ISS0 + IL_RT + Rb / double(nb)) : t1) / fk;
        }
        il_blk = Rb / double(nb) / fk;  // FIT6
        il_rq = double(rq_blk);
        // DBK round 19: the barrier tail per block boundary (the laggards' share of the block's read, less the chain
        // the next block pays anyway). In the lower bound (lb_at: a bound for every clock <= f) the chain is taken at
        // the firmware floor: its time in us is at most its cycles at f over F_MIN, while the share's time does not
        // fall at a lower clock (every read-bound term is a + b / f, b >= 0)
        // BLK-1b: on trb's read with edge (a) (TRB8's strips with the cross reads on NoC1, in0r_il.cpp order 0 / 1: the
        // default trb program) il_starve replaces the tail (the lower bound keeps the bounds below alone). The stock
        // reader's trb (1D_ILNOC1=0, tile reads) keeps DBK-1's tail: open, §2.46 BLK-1b
        const bool ea = ld.xr && il_order(nslot0) < 2 && il_a_enabled();
        const bool stv = cfg.trb && ea && il_stv_enabled();
        double il_tail = 0.0;
        if (il_tail_enabled() && nb > 1 && !stv) {
            // tail = a x Rb / nb: a = the laggards' share of a block (il_tail_frac), Rb / nb = one block's read time
            const double tail = il_tail_frac(*cfg.geo, Nt, pcn, w_tb, Kt, xnoc1, ibw, im) * Rb / double(nb);
            // ovl = the next block's chain (first issue IL_ISS0 + round trip IL_RT + in0 credit, multicast and flag).
            // FITTED: the chain as the overlap is chosen to fit five measured points, not derived (DESIGN §4 DBK-1)
            const double ovl =
                (IL_ISS0 + IL_RT + (cred + mc0 + fl0) * fk) * (t_il_lb ? std::max(1.0, f / clk::F_MIN) : 1.0);
            il_tail = double(nb - 1) * std::max(0.0, tail - ovl);  // at each of the nb - 1 block boundaries
        }
        // the read ends at the first request's issue and round trip + R (+ the tail), or at the reader's own chain
        double read_end = std::max(IL_ISS0 + IL_ISS + IL_RT + Rb + il_tail, chain);
        // BLK-1b: trb's read with share starvation (il_starve, per block): the slowest reader behind the fast readers'
        // blocks up to the slot window, the in0 sender's chain and every core's compute. Not in the lower bound
        // (lb_at): its regime test (backlog against the column queue) is not monotone in the clock, so lb_at keeps
        // the bounds above, which hold at every clock <= f
        double c_stv = 0.0;
        if (stv && !t_il_lb) {
            // PLN2 (DESIGN.md 2.54, PLN-3): il_starve's inputs at a clock g, in AICLK cycles. Every one is
            // non-increasing in cycles as g falls (the door, channel and in0 read terms are bytes at CH_GBPS / g or a
            // ns part; the link, issue, round trip, credit, multicast and compute terms are cycles), so il_starve's
            // schedule at g is feasible at every clock below g (PLN's argument, §2.50). Its admission test (S enters
            // the column queue when the backlog falls to C; an F block that arrives first is served first) is a race,
            // not monotone: a few cycles decide whether S waits behind whole F blocks (trb_m32 pcn 1 ibw 32: in0 block
            // 4's delivery 7 cycles earlier at 0.825 than at 0.85 GHz admits F's block 5 ahead of S, +2.5 k cycles).
            // The price takes the feasibility bound: il_starve on the STV_F_STEP grid from the grid point at or above f
            // up to F_MAX, the least in cycles (each grid point's schedule is feasible at f). Piecewise constant in
            // cycles, so the price in cycles cannot rise as the clock falls
            const int64_t cap_q = il_fifo_cap(*cfg.geo, Nt, pcn, w_tb, Kt, xnoc1, ibw, im);
            const double atb_d = double(atb);
            const auto stv_at = [&](double g) {
                const double gk = g * 1e3;
                const double dc = double(rd_b) / (noc::CH_GBPS / g);
                const double Rg = rb_at(g);
                const double D = Rg / double(nb);
                const double DF = D - D / double(n);  // the busiest door's block less the slowest reader's share
                // the in0 block's bytes on the busiest bank (act_b) at the channel rate
                const double D0w = din ? act_b / (noc::CH_GBPS / g) : 0.0;
                // PLN2 (PLN-3): the column queue drains at the busiest door's served rate, one read per Rg / nbmax
                // cycles (the bound that sets D and DF: the response link, the channel or the door floor), not the
                // channel's dc alone: with the link binding, dc shrank with the clock while DF did not, so the queue's
                // capacity counted fewer of DF's reads at a lower clock
                const double rd_cyc = nbmax > 0.0 ? std::max(dc, Rg / nbmax) : dc;
                const double Cw = double(cap_q) * rd_cyc / double(IL_COL_DOORS);
                // the in0 read at g (as r0 / rd0 / L0 above)
                const double r0g =
                    din ? std::min(atb_d * g / (in0_page_cyc(cfg) * rd1_iss(k0, in0_page_cyc(cfg))),
                                   8 * C::CH_PG_GBPS * c2::in0_bank_balance(Mr, Kt, ibw, nb) * effr0)
                        : atb_d * g / in0_l1_page_cyc(cfg);
                const double L0g = din ? noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, g)
                                       : noc::at_clock_us(C::L_PAGE_L1, 0.0, g);
                return il_starve(nb, nslot0, nslot1, ea, DF, D0w, din, Cw, dc, double(rq_blk), t_blk * fk,
                                 reload * fk, cred * fk, c2::mcast_us(double(Bmc), nmc, H, g, x2s) * gk,
                                 c2::flag_us(H, g) * gk, L0g * gk, double(B0) / (r0g * 1e3) * gk);
            };
            IlStv s{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
            for (double g = stv_grid_up(f);; g = stv_grid_up(g + STV_F_STEP / 2)) {
                const IlStv sg = stv_at(g);
                if (!(sg.c_last > 0.0)) {  // (il_starve's unreachable empty result: no bound from this point)
                    if (g >= clk::F_MAX) {
                        break;
                    }
                    continue;
                }
                s.read_end = std::min(s.read_end, sg.read_end);
                s.c_last = std::min(s.c_last, sg.c_last);
                if (g >= clk::F_MAX) {
                    break;
                }
            }
            if (std::isfinite(s.c_last)) {
                read_end = std::max(read_end, s.read_end);
                c_stv = s.c_last;
            }
        }
        IlOut o;
        // then the last block's compute (+ reload), or the compute chain alone (nb blocks back to back): the later
        o.C_last =
            std::max({read_end + (t_blk + reload) * fk, double(nb) * t_blk * fk + reload * fk, c_stv}) / fk;
        o.last = read_end / fk;
        o.A0 = (IL_ISS0 + IL_ISS + IL_RT) / fk;
        o.B0 = o.A0;
        ilo = o;
    } else if (ilq) {
        ilo = simulate_il(Kt, Nt, w_tb, cfg, f, nb, nslot0, nslot1, t_blk, reload, rd0, L0, mc0, fl0, cred, iss0,
                          q_frac, n, din, w_in0, own, atb, n0);
        if (t_ilr) {
            t_ilr->T_of = nullptr;  // (it refers to this call's locals)
        }
    }

    std::vector<double> C_end(nb, 0.0), Cs_end(nb, 0.0);
    double risc0 = 0.0, stream0 = 0.0, r1 = 0.0;
    std::map<int64_t, double> rd_end0;
    double exp0 = 0.0, exp1 = 0.0, A0 = 0.0, B0_ = 0.0, A_prev = 0.0;
    const std::vector<double>& Cown = own ? Cs_end : C_end;
    // N15: the strip reads' channel windows per block (in0 pages wait behind them) and the receivers' credit atomics
    // at the sender's NIU per block
    std::vector<std::pair<double, double>> win, crw;
    // (FAB ded: the credits land at the multicasting RISC's NoC1 NIU, the pages at RISCV_0's NoC0 NIU: apart)
    const double a_cred = ded ? 0.0 : double(std::max<int64_t>(0, n - 1)) * noc::ATOM_TGT / fk;
    const double r_land = double(n0 * noc::flits(double(atb))) / fk;
    // L1W: contended L1-weight responses slow the box's NoC1 landings (l1_land_contended); the slices' in1 block windows
    // are computed ahead (block j needs C_end[j - nslot1] only; an interleaved read has nslot1 <= 2: block k + 1's
    // window is known at block k)
    const bool l1_cont = l1_land_contended(cfg, Nt, ibw, w_tb, nreq1, req1.value(), f);
    std::vector<std::pair<double, double>> w1;
    double r1_ahead = 0.0;
    const double rd1c_w = rd1c, rd1ch_w = rd1ch;  // (no structured bindings in the lambda's captures)
    auto in1_upto = [&](int64_t k) {  // at block k: the windows of blocks up to k - 1 + nslot1
        const int64_t last = std::min(nb - 1, k - 1 + nslot1);
        while (l1_cont && int64_t(w1.size()) <= last) {
            const int64_t j = int64_t(w1.size());
            const double t1 = std::max(r1_ahead, j >= nslot1 ? C_end[j - nslot1] : NEG);
            r1_ahead = std::max({t1 + L1 + rd1c_w, t1 + rd1ch_w, t1 + iss1});
            w1.emplace_back(t1, r1_ahead);
        }
    };
    // a contended landing at half the port (LINK_B / 2): slowed multicasts landed at 26.6-30.8 B/clk. Measured: P5g,
    // DESIGN §2.18 N6 (L1W, NAT-4). The slowdown factors are that rate over the unslowed landing rate
    const double land_b = C::LINK_B_CLK / 2;  // B/clk
    const double rd0_slow = std::min(1.0, land_b / (double(B0) / (rd0 * fk)));
    const double mc_fix = (noc::PKT_GAP + noc::PR_FIX + noc::PR_HOP * H) / fk;  // reservation: not a landing
    const double mc_slow = std::min(1.0, land_b / (double(Bmc) / ((mc0 - mc_fix) * fk)));
    auto in0_read = [&](double t, double stream0_) {
        double done = l1_cont ? land_end(std::max(t + L0, stream0_), rd0, rd0_slow, w1)
                              : std::max(t + L0, stream0_) + rd0;
        if (din && w_in0 != 0.0) {
            const double t_last = done - L0 / 2;
            bool open = false;
            for (size_t i = win.size() > 3 ? win.size() - 3 : 0; i < win.size(); ++i) {
                open = open || (win[i].first <= t_last && t_last <= win[i].second);
            }
            if (open) {
                done += w_in0;
            }
        }
        const double r0_ = done - rd0;
        double busy = 0.0;
        for (size_t i = crw.size() > 2 ? crw.size() - 2 : 0; i < crw.size(); ++i) {
            const auto [a0, a1] = crw[i];
            busy += std::min(a_cred, std::max(0.0, a1 - std::max(a0, r0_)));
        }
        const double e = r0_ + r_land + busy;
        return e > done ? e : done;
    };
    // P8 (DESIGN.md 2.39): the strip program's price as closed formulas, no block stepping. Its loops run once per K
    // block: the in0 sender (read, multicast, flag), every core's strip read, compute, and the CB slots that tie the
    // senders to compute. Each loop's cycle mean is an explicit sum of the per-block terms above; the steady period lam
    // is the largest. Two terms depend on lam, both non-increasing in it (so lam = Lam(lam) has one root): the in0
    // read's door wait (it waits behind a strip request when its last page lands inside a block's strip window: the
    // windows' duty over the period) and, for a contended L1 weight, the in0 landing and multicast slowed during the
    // in1 windows (the same duty). The sender's NIU takes the block's pages and the receivers' credit atomics (r_land +
    // a_cred per block). The in0 prefetch is the fixed kernel's (as 2D, 2.37: the next block's reads go out as soon as
    // the sender's own slot frees). T = each chain's first block (block 0's equations) + its middle blocks at its period
    // + its last interval (max-plus over the chains), the last block's compute and the writer's tail.
    // IL0 (DESIGN.md 2.33 round 15): an in-place il price (ILCF2) runs the same closed form for its in0 sender's chain
    // and slots, with no strip read (the il read is ILCF2's bound): C_last is the later of the two
    const bool closed = !ilq && !sim_1d();
    const bool il_in0 = ilq && il_cf_enabled() && il0_enabled();
    double C_last_c = 0.0, r1_last_c = 0.0;
    if (closed || il_in0) {
        const bool pf = nslot0 > 2 && nb > 1, ra = !ilq && nslot1 > 2 && nb > 1;
        const bool ila = il_in0 && il_T1 >= 0.0;  // DBK (a)
        // FIT-3 (2): on a binding response link (resp_link_priced) the last-served reader's block is the link's block
        // + its re-issue (IL_ISS0 + the request's one-way trip, half the fence's torus round trip); block 0 the first
        // response and barrier + the link's block
        // (only where that link is the block's binding shared bound: rd1ch = max(channel, link) = link; a channel bound
        // (CH_MED, an in-situ rate) keeps its form)
        const double lk0 = (!ilq && fit3_enabled()) ? l1_resp_link_us(cfg, Nt, ibw, w_tb, f) : 0.0;
        const double lk = (lk0 > 0.0 && lk0 >= rd1ch * (1.0 - 1e-12)) ? lk0 : 0.0;
        const double reiss = lk > 0.0 ? (IL_ISS0 + noc::lat_oneway(double(noc::FENCE_RT_HOPS) / 2.0)) / fk : 0.0;
        // PLN3 (DESIGN.md 2.61): a straddled bank's door cannot overlap its block boundaries. Each of its readers also
        // reads another bank's segment, lands its block at the later of its two doors and issues the next block only
        // then (the strip read without read-ahead: issue k + 1 after k's barrier), so no reader of that door re-issues
        // while the door still serves block k: between its blocks the door waits one strip read's latency from the
        // block's start (L_RD_IN1, L1 here: the next block's issue up to its first request, the request's trip, and the
        // first response's trip and barrier). A bank with one reader of its own keeps its door busy (that reader
        // re-issues as soon as its own block lands), as before
        const double strad = (!ilq && rd1x > 0.0) ? rd1x + L1 : 0.0;
        const double W1 = ilq ? 0.0 : std::max({L1 + rd1c, rd1ch, iss1, lk + reiss, strad});  // a core's strip block, back to back
        const double Wwin = ilq ? 0.0 : std::max(L1 + rd1c, rd1ch);        // the block's strip window on the doors
        const double ns0 = double(nslot0), ns1 = double(nslot1);
        // FIT6: the strip block queued ahead of the dedicated sender's pages at the doors (DRAM weight strips only)
        // (FIT6 il: the il readers' block at the doors, Rb / nb, in place of the strip block)
        const double dedw = (ded && cfg.l1b == 0 && dedq_enabled()) ? (ilq ? il_blk : rd1ch) : 0.0;
        // TINY13: the tt sender's block lands no earlier than its share of the busiest door's il block after its issue
        // start (i0door_mode's note)
        const int dmode = i0door_mode();
        const double wd0 = (ilq && din && !ded && (!cfg.in0_amm || (cfg.pk && pk_door())) && cfg.l1b == 0 && dmode != 0)
                               ? std::min(1.0, dmode == 2 ? double(cdiv(n0, IL_BANKS)) / double(ibw * cdiv(pcn, IL_BANKS))
                                                          : double(n0) / std::max(1.0, il_rq)) *
                                     il_blk
                               : 0.0;
        // TINY14: both senders' per-block steps (i0blk_cyc)
        const double blk0 = (din && !ded) ? i0blk_cyc() / fk : 0.0;
        // the in0 read and multicast at a trial period
        auto rd0_at = [&](double lam) {
            double r = rd0;
            if (l1_cont) {
                const double d = std::min(1.0, W1 / lam);
                r = rd0 / (1.0 - d + d * rd0_slow);
            }
            if (din && w_in0 != 0.0) {
                r += w_in0 * std::min(1.0, Wwin / lam);
            }
            return r;
        };
        // the sender's NIU per block: the block's pages and the receivers' credit atomics. Back to back (the read
        // stream) every block's credits land during some read: r_land + a_cred. One read after the sender's
        // multicast: the credits for this block arrive fl0 + cred after the previous multicast ends (the receivers
        // see the flag, return their credits), the read lands from L0 on: only their overlap delays it
        const double busy1 = std::min(a_cred, std::max(0.0, fl0 + cred - std::max(fl0 + cred - a_cred, L0)));
        auto mc_at = [&](double lam) {
            if (!l1_cont) {
                return mc0 * (pf ? C::MC_RESP_SLOW : 1.0);
            }
            const double d = std::min(1.0, W1 / lam);
            return mc_fix + (mc0 - mc_fix) / (1.0 - d + d * mc_slow);
        };
        // the loops' cycle means at lam, by chain: 0 compute, 1 the in0 sender's own, 2 the strip read's own, 3 the
        // slot loops (through compute)
        std::array<double, 4> cl{};
        std::vector<std::pair<double, double>> slots;  // (mean, blocks per cycle) of the slot loops
        auto Lam = [&](double lam) {
            const double r0 = rd0_at(lam), mz = mc_at(lam);
            const double Rs = std::max(r0, r_land + a_cred), R0 = std::max({r0, r_land + busy1, wd0 - L0}) + blk0;
            cl = {t_blk, 0.0, 0.0, 0.0};
            slots.clear();
            // ---- in0 sender
            cl[1] = std::max(Rs, cred + mz + fl0);  // the read stream (the NIU); the receivers' credits after the flag
            if (ded) {
                // FAB: two RISCs: RISCV_0 issues and lands (iss0; L0 + R0 per block, nslot0 blocks in flight), RISCV_1
                // polls the landed count and multicasts (C_ISS_FLOOR + mz); a slot frees when its multicast has left
                cl[1] = std::max({cl[1], iss0, ded_h + mz});
                if (dedw > 0.0) {
                    // FIT6: a block lands lat after its issue starts; RISCV_0 keeps two blocks in flight (block g + 1's
                    // issue, then block g - 1's barrier), and block g's read waits for block g - nslot0's multicast
                    const double lat = std::max(iss0, r0) + std::max(L0, dedw);
                    cl[1] = std::max(cl[1], lat / 2.0);
                    slots.emplace_back((lat + ded_h + mz) / ns0, ns0);
                }
                slots.emplace_back((t_blk + cred + mz + fl0) / ns0, ns0);
                slots.emplace_back((iss0 + L0 + R0 + ded_h + mz) / ns0, ns0);
            } else {
            if (pf) {
                cl[1] = std::max({cl[1], iss0 + mz, L0 + R0 - q_frac * rd0 + mz, 0.5 * (L0 + R0 + mz)});
            } else {
                cl[1] = std::max(cl[1], std::max(iss0, L0 + R0) + mz);
            }
            // the receivers' slots (their credits, the multicast, the flag); the sender's own slot (its read and
            // multicast; with IN0_OWNSLOT its own compute does not wait for the flag)
            slots.emplace_back((t_blk + cred + mz + fl0) / ns0, ns0);
            slots.emplace_back((t_blk + L0 + R0 + mz + (own ? 0.0 : fl0)) / ns0, ns0);
            }
            // ---- strip read: the stream, its slot (read-ahead: the next block's issue before the push)
            cl[2] = W1;
            if (ra) {
                slots.emplace_back((t_blk + W1 + iss1) / ns1, ns1);
                slots.emplace_back((t_blk + iss1) / (ns1 - 1.0), ns1 - 1.0);
            } else {
                slots.emplace_back((t_blk + W1) / ns1, ns1);
            }
            if (ila) {
                // DBK (a): in0 block k delivered, in1 block k + 1 one reader block later, its compute, the in0 slot of
                // block k + 1 + nslot0 freed, that block's credits, multicast and flag: nslot0 + 1 blocks per cycle
                slots.emplace_back((il_T1 + t_blk + cred + mz + fl0) / (ns0 + 1.0), ns0 + 1.0);
            }
            double L = std::max({cl[0], cl[1], cl[2]});
            for (const auto& [mu, n_] : slots) {
                cl[3] = std::max(cl[3], mu);
                L = std::max(L, mu);
            }
            return L;
        };
        // lam = Lam(lam): Lam is non-increasing in lam, so one root; regula falsi (Illinois) from Lam(inf), as 2D
        // (DESIGN §2.37)
        double lam = t_blk;
        if (nb > 1) {
            const bool fixed = !(l1_cont || (din && w_in0 != 0.0));
            double lo = Lam(1e30);
            if (!fixed) {
                double hi = Lam(lo);
                if (hi > lo * (1 + 1e-12)) {
                    double glo = hi - lo, ghi = Lam(hi) - hi;  // glo > 0 >= ghi
                    int side = 0;
                    for (int i = 0; i < 40 && hi - lo > 1e-9 * hi; ++i) {
                        const double x = (lo * ghi - hi * glo) / (ghi - glo);
                        const double gx = Lam(x) - x;
                        if (gx > 0) {
                            lo = x;
                            glo = gx;
                            if (side == -1) {
                                ghi *= 0.5;
                            }
                            side = -1;
                        } else {
                            hi = x;
                            ghi = gx;
                            if (gx == 0) {
                                break;
                            }
                            if (side == 1) {
                                glo *= 0.5;
                            }
                            side = 1;
                        }
                    }
                    lo = hi;
                }
            }
            lam = lo;
            Lam(lam);
        }
        const double r0 = rd0_at(lam), mz = mc_at(lam);
        const double Rs = std::max(r0, r_land + a_cred), R0 = std::max({r0, r_land + busy1, wd0 - L0}) + blk0;
        // ---- block 0 (fill): both senders from t = 0, nothing gated by a slot; its own windows
        in1_upto(0);
        win.emplace_back(0.0, Wwin);
        crw.emplace_back(cred - a_cred, cred);
        {
            double t = 0.0;
            const double done0 = std::max(in0_read(t, 0.0), wd0) + blk0;  // TINY13
            t = std::max(t + iss0, done0 - q_frac * rd0);
            double slow = 1.0;
            if (pf && !ded) {  // the prefetch of block 1 (FAB ded: on RISCV_0, beside the multicast)
                const double done1 = in0_read(t, done0);
                t = std::max(t + iss0, done1 - q_frac * rd0);
                slow = C::MC_RESP_SLOW;
            }
            // FIT6: the dedicated sender's block 0 lands one strip block after its read (the doors' queue)
            const double pub0 = dedw > 0.0 ? std::max(iss0, rd0) + std::max(L0, dedw) : done0;
            t = std::max({t, pub0 + ded_h, cred});
            t = l1_cont ? land_end(t + mc_fix, mc0 - mc_fix, mc_slow, w1) : t + mc0 * slow;
            A0 = t + fl0;
        }
        const double r1_0 = lk > 0.0 ? std::max({L1 + rd1c, rd1ch, iss1, L1 + lk}) : W1;  // FIT-3 (2): block 0
        B0_ = (ra ? r1_0 + iss1 : r1_0);
        if (ila) {
            B0_ = std::max(B0_, il_T1);  // DBK (a): block 0's in1 from t = 0
        }
        const double fill = std::max(A0, B0_);
        if (nb == 1) {
            C_last_c = std::max(A0 + t_blk, B0_ + t_mm) + reload;  // (FIT4: the transpose pass before in1)
            r1_last_c = std::min(B0_, fill);  // PLN2 (PLN-2): the one in1 block's landing
        } else {
            const double nbd = double(nb);
            // the in0 chain's last interval: its last iteration issues no read (prefetched) and no prefetch
            double last1 = cl[1];
            if (pf) {
                const bool stream = Rs >= cl[1] * (1.0 - 1e-12);
                last1 = mz + std::max({0.0, fl0 + cred, stream ? Rs - mz : L0 + R0 - cl[1]});
            }
            // the strip chain: block j delivered at r1_0 + j W1, plus the next block's issue (read-ahead), plus the
            // read-ahead steal while the reader is door-bound (j >= 1: it reads block j right after block j - 1, not
            // after its slot frees). It is door-bound until its slot gates it: block j's read waits for C_end[j - ns1]
            // once that is later than r1_{j-1}. Each chain's C_end[i] >= S_c(i) + t_blk is a line in i, so the first
            // gated block j* is where the first of these lines crosses the reader's line r1_0 + (j - 1) W1
            const int64_t ns1i = int64_t(nslot1);
            int64_t jstar = nb;  // the first gated block (nb: door-bound through the last)
            auto cross = [&](double a, double b) {  // the first j >= ns1 with a + b j < 0 (nb: none before nb)
                const double j0 = double(ns1i);
                if (a + b * j0 < 0.0) {
                    return ns1i;
                }
                if (b >= 0.0) {
                    return nb;
                }
                const double jj = std::floor(-a / b) + 1.0;
                return jj >= nbd ? nb : std::max(ns1i, int64_t(jj));
            };
            if (steal != 0.0 && nb > ns1i) {
                // the reader against its own deliveries (with the steal), against the in0 chain's and compute's
                jstar = std::min(jstar, cross((ns1 - 1.0) * W1 - steal - (ra ? iss1 : 0.0) - t_blk, 0.0));
                jstar = std::min(jstar, cross(r1_0 - W1 - A0 + ns1 * cl[1] - t_blk, W1 - cl[1]));
                jstar = std::min(jstar, cross(r1_0 - W1 - fill + (ns1 - 1.0) * t_blk, W1 - t_blk));
            }
            auto S0 = [&](int64_t j) { return j < nb - 1 ? A0 + double(j) * cl[1] : A0 + (nbd - 2.0) * cl[1] + last1; };
            auto S1 = [&](int64_t j) {
                if (ila) {  // DBK (a): block 0 from t = 0, block j one reader block after in0 block j - 1
                    return j == 0 ? il_T1 : S0(j - 1) + il_T1;
                }
                return r1_0 + double(j) * W1 + (j >= 1 && j < jstar ? steal : 0.0) + (ra && j < nb - 1 ? iss1 : 0.0);
            };
            // from compute's end of block j to the last block's end: d = nb - 1 - j steps, each compute (t_blk) or a
            // slot loop's cycle (s blocks in s mu)
            auto P = [&](int64_t d) {
                double v = double(d) * t_blk;
                for (const auto& [mu, sb] : slots) {
                    const int64_t si = std::max<int64_t>(1, int64_t(sb));
                    if (mu > t_blk) {
                        v = std::max(v, double(d / si) * double(si) * mu + double(d % si) * t_blk);
                    }
                }
                return v;
            };
            // C_end[nb - 1] = the latest path: a chain delivers block j, compute takes it, then compute steps or slot
            // loops to the last block. S_c is linear in j between its breaks (0, 1, j*, nb - 1) and P a staircase of
            // step <= 3, so the latest path starts within 3 blocks of a break
            // a sender chain re-entered through a slot: compute's end of block j frees the slot of block j + s, the
            // sender delivers that block a gap later and runs at its own period to the last block (the in0 chain after
            // its own slot or the receivers', the strip chain after its slot)
            auto via = [&](int64_t j, double cs, double ce) {  // cs / ce: the sender's own compute end / compute end
                double v = NEG;
                const double fin = nbd - 1.0;
                auto in0_to_end = [&](double y, int64_t i) {
                    return i >= nb - 1 ? y : y + double(nb - 2 - i) * cl[1] + last1;
                };
                // in0: own slot (its read, multicast and flag), the receivers' slots (credits, multicast, flag)
                if (j + nslot0 <= nb - 1) {
                    const int64_t i = j + int64_t(nslot0);
                    if (!ded) {  // (FAB ded: the sender core computes nothing; its slot frees after the multicast)
                        v = std::max(v, in0_to_end((own ? cs : ce) + L0 + R0 + mz + fl0, i));
                    }
                    v = std::max(v, in0_to_end(ce + cred + mz + fl0, i));
                    if (ila && i <= nb - 2) {  // DBK (a): the last in1 block one reader block after in0 block nb - 2
                        v = std::max(v, ce + cred + mz + fl0 + double(nb - 2 - i) * cl[1] + il_T1);
                    }
                }
                // the strip read after its slot (its read; with read-ahead the next block's issue)
                if (j + ns1i <= nb - 1) {
                    const int64_t i = j + ns1i;
                    v = std::max(v, ce + W1 + (fin - double(i)) * W1);
                }
                return v;
            };
            // (FIT4: block j ends at max(in0 + t_blk, in1 + t_mm): the transpose pass runs before the in1 wait)
            const double ce0 = std::max(A0 + t_blk, B0_ + t_mm);
            double c_end = ce0 + P(nb - 1);
            c_end = std::max(c_end, via(0, ce0, ce0) + t_blk);
            for (const int64_t bk : {int64_t(0), int64_t(1), jstar, nb - 1}) {
                for (int64_t j = std::max<int64_t>(0, bk - 3); j <= std::min<int64_t>(nb - 1, bk + 3); ++j) {
                    const double ce = std::max(S0(j) + t_blk, S1(j) + t_mm);
                    c_end = std::max(c_end, ce + P(nb - 1 - j));
                    const double cs = std::max(S0(j) - fl0 + t_blk, S1(j) + t_mm);
                    c_end = std::max(c_end, via(j, cs, ce) + t_blk);
                }
            }
            const double c_last = c_end + reload;
            C_last_c = c_last;
            // PLN2 (PLN-2): the core's last in1 landing, for the bias read: block nb - 1 delivered on the strip chain
            // (S1), or after its slot frees (block nb - 1 - nslot1 computed: at most c_end - nslot1 t_blk) and one
            // strip block (W1); not after the last block's compute starts
            r1_last_c = std::min(c_end - t_blk, std::max(S1(nb - 1), c_end - double(ns1i) * t_blk + W1));
            const double wait = (nbd - 2.0) * std::max(0.0, std::max(cl[1], cl[2]) - t_blk);
            if (cl[1] >= cl[2]) {
                exp0 = wait;
            } else {
                exp1 = wait;
            }
        }
        r1 = 0.0;
    }
    for (int64_t k = 0; k < nb && !ilq && !closed; ++k) {
        in1_upto(k);
        const double slot_free = k >= nslot0 ? C_end[k - nslot0] : NEG;
        const double ready = std::max(A_prev, slot_free) + cred;
        const double own_free = k >= nslot0 ? Cown[k - nslot0] : NEG;
        double t = std::max(risc0, own_free);
        crw.emplace_back(ready - a_cred, ready);
        {
            const double s1k = k >= nslot1 ? C_end[k - nslot1] : NEG;
            const double t1k = std::max(r1, s1k);
            win.emplace_back(t1k, std::max(t1k + L1 + rd1c, t1k + rd1ch));
        }
        if (!rd_end0.contains(k)) {
            const double done = in0_read(t, stream0);
            stream0 = rd_end0[k] = done;
            t = std::max(t + iss0, done - q_frac * rd0);
        }
        double slow = 1.0;
        const int64_t nxt = k + 1 - nslot0;
        if (nslot0 > 2 && k + 1 < nb && ((0 <= nxt && nxt < k) ? Cown[nxt] : (nxt < 0 ? NEG : INF)) <= t) {
            const double done = in0_read(t, stream0);
            stream0 = rd_end0[k + 1] = done;
            t = std::max(t + iss0, done - q_frac * rd0);
            slow = C::MC_RESP_SLOW;
        }
        t = std::max({t, rd_end0.at(k), ready});
        t = l1_cont ? land_end(t + mc_fix, mc0 - mc_fix, mc_slow, w1) : t + mc0 * slow;
        const double A_own = t;
        const double A = t + fl0;
        A_prev = A;
        risc0 = t;
        // in1 of a core: block k's reads when its slot is free, after the previous block's barrier
        const double slot1 = k >= nslot1 ? C_end[k - nslot1] : NEG;
        const bool door_bound = r1 >= slot1;
        const double t1 = std::max(r1, slot1);
        r1 = std::max({t1 + L1 + rd1c, t1 + rd1ch, t1 + iss1});
        const double r1s = r1 + ((k > 0 && door_bound) ? steal : 0.0);
        double b1 = r1s;
        if (nslot1 > 2 && k + 1 < nb) {
            const int64_t nx1 = k + 1 - nslot1;
            b1 = std::max(r1s, nx1 >= 0 ? C_end[nx1] : NEG) + iss1;
        }
        const double prev = k > 0 ? C_end[k - 1] : 0.0;
        const double start = std::max(std::max(prev, A), b1 - t_tra);  // (FIT4: the transpose pass before in1)
        if (k > 0 && start > prev) {
            if (A >= b1 - t_tra) {
                exp0 += start - prev;
            } else {
                exp1 += start - prev;
            }
        }
        if (k == 0) {
            A0 = A;
            B0_ = b1;
        }
        const double tail = k == nb - 1 ? reload : 0.0;
        C_end[k] = start + t_blk + tail;
        Cs_end[k] = std::max({k > 0 ? Cs_end[k - 1] : 0.0, A_own, b1 - t_tra}) + t_blk + tail;
    }

    if (ilq) {
        C_end.back() = il_in0 ? std::max(ilo->C_last, C_last_c) : ilo->C_last;  // IL0
        r1 = ilo->last;
        A0 = ilo->A0;
        B0_ = ilo->B0;
    }

    // ---- output
    // P8: the writer's tail over the last block's subblocks in closed form (avail_j and wr_j are maxima of lines in j:
    // largest at j = 0 or nsub - 1)
    // KRN7: fence-early's early round before the last subblock's write: max(chain to it + round, avail(n - 1)) + w
    auto span_closed = [&](double C_last, bool e) {
        const double last_start = C_last - t_blk - reload;
        const double ns = double(nsub), per_sub = (t_blk + reload) / ns + mth1 + rm_u1;
        // PLN2 (PLN-2): the bias tiles land bias_lat after the core's last in1 landing (as span_of)
        const double b_rdy = cfg.bias ? r1_last_c + bias_lat : NEG;
        auto avail = [&](double j) {
            return std::max(last_start + std::max((j + 1.0) * per_sub + p_act, per_sub + (j + 1.0) * p_act),
                            b_rdy + (j + 1.0) * p_act);
        };
        const double a0 = avail(0.0), an = avail(ns - 1.0);
        const double er = e ? fe_round / fk : 0.0;
        double wr = std::max({std::max(last_start, b_rdy) + ns * w + er, a0 + ns * w + er, an + w});
        if (f3w) {  // FIT-3 (3)
            wr += f3_tail(e) / fk;
            if (door_cyc != 0.0) {
                wr = std::max(wr, a0 + (door_cyc + f3_door_back) / fk);
            }
            return std::max({wr, C_last, an});
        }
        if (door_cyc != 0.0) {
            wr = std::max(wr, a0 + door_cyc / fk);
        }
        wr = std::max(wr, an + (rtt_of(e) + C::C_WPG * double(sh) * double(sw) * osc) / fk);
        return std::max({wr, C_last, an});
    };
    // KRN7: the fence pick. Priced: fence-early unless flush-first prices strictly lower; a tie goes to fence-early
    // (MODELLING CHOICE on stamps, not a priced term: the 1D zone probe, exabox 288412, measured fence-early's writer
    // tail (the last subblock's wait to the writer's end) 9-243 cycles shorter in 5 / 5 cells, including the
    // one-subblock ones where both arms price the same: the read round trip overlaps the last subblock's posted drain)
    auto span_arm = [&](bool e) { return closed ? span_closed(C_last_c, e) : span_of(C_end.back(), r1, e); };
    if (fe_any && fe_mode == FenceEarly::Priced) {
        fe = span_arm(true) <= span_arm(false);
    }
    // FIT-3 (1): the reader's preamble before its first request (the timeline above starts at that request)
    const double span0 = span_arm(fe), span = span0 + pre_1d_cyc() / fk;
    const double c_last_v = closed ? C_last_c : C_end.back();

    // ---- TDP activity: compute busy cycles + DRAM bytes + NoC-only bytes
    // busy core-cycles over the run; the clock solve takes clk::clock(busy / T) (DESIGN §1.8, §2.0 "Clock"). Compute:
    // per core Mt pcn Kt pairs x cyc + per block (c_blk + C_NOCW) + reload. il: x clk::duty_k at the FPU duty d = MVMUL
    // cycles (16 per pair per fidelity phase) / busy cycles, with ACT's measured points below the 2D range (DUTY_K_IL,
    // DESIGN §2.28 / §2.30). FIT2c (DESIGN §2.48): every 1D plan, not only il (it replaces power_ratio, the FITTED
    // MEAS_cp s2 lumped LoFi 1x1 ratio PR_LOFI_1x1 0.75 / 0.91: the same FPU-duty mechanism, measured)
    double busy;
    {  // NTP: power per busy cycle by FPU duty, with ACT's points below the 2D range (_mode1d); FIT2c: every 1D plan
        const double per_core = double(Mt * pcn * Kt) * cyc + double(nb) * (cblk + C::C_NOCW) + rl_cyc;
        busy = busy_1d(dtype, fid, ilq, sh, sw, n, per_core, double(c2::mv_pair_cycles(fid, cfg.th, cfg.tw) * Mt * pcn * Kt),
                       double(cfg.atbv()), cfg.th);  // (PK: the 32-row page's format)
    }
    const int64_t A_b = Mr * Kt * atb, W_b = Kt * Nt * w_tb;
    const double O_b = out_bytes(cfg, Mt, Nt);
    const int64_t W_dram = cfg.l1b ? 0 : W_b, W_noc = cfg.l1b ? W_b : 0;  // L1W: an L1 weight's bytes are NoC energy
    // DRAM bytes: the weight, a DRAM activation, a DRAM output. NoC-only bytes: the in0 multicast (counted once, [A]
    // register), an L1 activation's read, an L1 weight, an L1 output. CP s3 per-byte constants (C)
    busy += clk::k_dram_b() * (double(W_dram + (din ? A_b : 0)) + (dout ? O_b : 0.0));
    busy += clk::k_noc_b() * (double(A_b + (din ? 0 : A_b) + W_noc) + (dout ? 0.0 : O_b));
    busy += dout ? out_wreq_busy_1d(Mt, Nt, pcn, cfg) : 0.0;  // NAT25 (DESIGN.md 2.99.4)
    Terms tm;
    tm.f = f;
    tm.cores = uint32_t(ded ? n + 1 : n);  // (FAB: + the dedicated sender core)
    tm.nb = uint32_t(nb);
    tm.fill = std::max(A0, B0_);
    tm.compute = double(nb) * t_blk;
    tm.reload = reload;
    tm.blk_c = t_blk;
    tm.blk_in0_rd = rd0;
    tm.blk_in0_mc = mc0 + fl0;
    tm.blk_in1_rd = rd1 + L1;
    tm.exp_in0 = exp0;
    tm.exp_in1 = exp1;
    tm.out_w = w;
    tm.out_tail = span0 - c_last_v;
    tm.cyc = cyc;
    tm.busy = busy;
    tm.fence_early = fe;
    // TINY16 (DESIGN.md 2.97 TINY16): PK only where its compute binds. PK's gain is its compute (32-row tiles: 4x the
    // rows of an 8-row pair for 1.4x the cycles); where its block is shorter than the sender's serial chain (issue +
    // multicast + flag: Mt32 <= 2 at few pages, 298736 zones) or than the il weight read of its block (Rb / nb: the
    // read floor, which 298801 measured at 0.81-0.90 of its channel price at N 16384, flat in the subblock shape and
    // pcn and proportional to the weight's bytes, so not the 1 x 1 compute term TINY15 suspected), the call is bound
    // by a resource PK does not speed up, and PK's price there is under its measured time (TINY13b-1). Debug hook
    // PK_CB=0: off; PK_CB=s: the sender's chain only (A / B only)
    // The test is the call's, not the candidate's: the block's compute at the finest slice width the grid allows
    // (pk_pcn0; the block's pairs scale with pcn), so a wider slice on fewer cores, slower overall, cannot pass it where
    // the finest cannot (ABBA 298876 / 298877: with the candidate's own block, PK moved to pcn 13-20 and lost there).
    // PK_CB=c: the candidate's own block (A / B only)
    if (cfg.pk && !cfg.pk_rep) {
        const std::string cb = debug::get_or("PK_CB", "1");
        const double tb0 = (cb == "c" || cfg.pk_pcn0 == 0) ? t_blk : t_blk * double(cfg.pk_pcn0) / double(pcn);
        if (cb != "0" && (tb0 < iss0 + mc0 + fl0 || (cb != "s" && tb0 < il_blk))) {
            return {std::numeric_limits<double>::infinity(), tm};
        }
    }
    return {span, tm};
}

std::pair<double, Terms> estimate(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid,
                                  const Cfg& cfg, Io io, int64_t w_tb, const Segs& segs, double f_lo, double act_cyc) {
    auto run = [&](double f) {
        auto [span, tm] = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, act_cyc);
        tm.disp = dispatch_terms(cfg, Nt, w_tb, segs, f);
        const double d = tm.disp ? tm.disp->disp_bin : 0.0;  // FLR
        const double per = period1d(span, tm.cores, f);       // FIT-3b
        return std::make_pair(d > per ? d : per, tm);
    };
    // FIT-3b (DESIGN.md 2.48): the TDP contour's points (clock.hpp: tt-metal matmuls timed in traced loops) count busy
    // cycles over the measured period, which holds the replay boundary's share; the model-like price does not, so the
    // activity adds it back (TRC's replay10 of this plan) or the clock solve would read a higher activity and a lower
    // clock than the contour's own points (QB2 t5120_m128 prep: ibw 8 solved 1.22 GHz against ibw 10's 1.24, both
    // measured 1.32-1.33, ibw 8 1.9 % faster)
    auto act_extra = [&](const Terms& tm) { return fit3b_enabled() && tm.disp ? tm.disp->replay10 : 0.0; };
    if (il_applies(cfg) && il_cf_enabled()) {
        // ILCF2: T(f) is a max of a + b / f terms (the door channel's time per read is fixed in us, every other term
        // counts cycles) and the activity does not depend on f: the clock's fixed point in closed form
        const auto& cv = clk::curve_cached(dtype, fid, cfg.dst16);
        if (cv.monotone) {
            const double busy = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, C::F_MAX, dtype, segs, act_cyc).second.busy;
            // FIT-3b: the activity over the protocol's period (T + the replay share), the time base of the contour's points
            const auto fT = clk::fixed_clock([&](double f) { const auto r = run(f); return r.first + act_extra(r.second); },
                                             busy, cv);
            const double f = std::max(fT.first, f_lo);
            return run(f);
        }
    }
    // otherwise the fixed point f = clock(busy / T(f)) by clk::solve_clock (regula falsi from F_MAX; tolerance 5e-4 =
    // TIE, the solve's resolution; at most 10 runs; DESIGN §2.0 "Clock" / "Ties")
    auto act = [&](double T, const Terms& tm, double) {
        return clk::clock(dtype, fid, tm.busy / ((T + act_extra(tm)) * 1e3), cfg.dst16);
    };
    const auto r = clk::solve_clock<Terms>(run, act, C::F_MAX, 5e-4, 10, f_lo);
    return {r.T, r.state};
}

// ------------------------------------------------------------------- IBW round 11: the request-level il price
namespace {

// estimate's run(f) with the request-level read under context q (this thread): nullopt when abandoned (q.aborted)
std::optional<std::pair<double, Terms>> il_req_run(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype,
                                                   const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
                                                   const Segs& segs, double f, double act_cyc, IlReqCtx& q) {
    const auto disp = dispatch_terms(cfg, Nt, w_tb, segs, f);
    q.disp_bin = disp ? disp->disp_bin : 0.0;
    q.aborted = false;
    IlReqCtx* const prev = t_ilr;
    t_ilr = &q;
    std::pair<double, Terms> r;
    try {
        r = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, act_cyc);
    } catch (...) {
        t_ilr = prev;
        throw;
    }
    t_ilr = prev;
    if (q.aborted) {
        return std::nullopt;
    }
    r.second.disp = disp;
    const double d = q.disp_bin, per = period1d(r.first, r.second.cores, f);  // FIT-3b
    return std::make_pair(d > per ? d : per, r.second);
}

// body(j) for j in [0, count) on up to n threads (dynamic order: next index to the next free thread); the first
// exception stops the rest and is rethrown
template <typename F>
void par_for(size_t count, unsigned n, F&& body) {
    std::atomic<size_t> nx{0};
    std::exception_ptr err;
    std::mutex mu;
    const bool fab = fabric_bit();  // FAB: the caller's fabric bit (thread-local) on every worker
    const auto mdl = clk::model_ptr();  // CAL: the caller's clock model (thread-local) on every worker
    auto wk = [&] {
        const FabricScope fab_scope(fab);
        const clk::ModelScope clk_scope(mdl);
        for (;;) {
            const size_t j = nx.fetch_add(1);
            if (j >= count) {
                return;
            }
            try {
                body(j);
            } catch (...) {
                std::lock_guard<std::mutex> g(mu);
                if (!err) {
                    err = std::current_exception();
                }
                nx.store(count);
                return;
            }
        }
    };
    std::vector<std::thread> th;
    for (size_t i = 1; i < std::min<size_t>(n, count); ++i) {
        th.emplace_back(wk);
    }
    wk();
    for (auto& x : th) {
        x.join();
    }
    if (err) {
        std::rethrow_exception(err);
    }
}

struct ReqPick {
    size_t i = 0;  // index into the refined list
    double t = 0;
    Terms tm;
};

// _mode1d._il_req_refine. The 1D il candidates (in lower_bound order) priced with the request-level read at their own
// clocks: phase 1 each one's fluid estimate (its solved clock: the single stage; T is not monotone in the clock, so no
// bound from F_MAX) and its whole-run capacity bound on T there; phase 2 best-first by that bound, every run abandoned
// once its hard bound on T passes min(best x tie, lim) (best: the walk's least T, from seed), the walk stopped once a
// whole-run bound does. Exact: no candidate whose T is within the tie of the final best (and below lim) is abandoned or
// skipped, so the result does not depend on the threads' order. -> those candidates (T <= final best x tie, T < lim)
std::vector<ReqPick> il_req_refine(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid,
                                   Io io, int64_t w_tb, const Segs& segs, double act_cyc,
                                   const std::vector<const Cfg*>& ils, double seed, double lim, double tie) {
    const size_t m = ils.size();
    unsigned nth = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
    // Debug hook 1D_ILR_THREADS (_debug.py): the refine's worker count (measurement only; default min(16, cores)).
    // 1D_ILCF=0 path only
    if (const auto th = debug::get_or("1D_ILR_THREADS", ""); !th.empty()) {  // measurement only: the worker count
        nth = std::max(1U, unsigned(std::stoul(th)));
    }
    std::vector<double> fq(m, 0.0), lbq(m, 0.0);
    par_for(m, nth, [&](size_t j) {
        fq[j] = estimate(Mt, Kt, Nt, dtype, fid, *ils[j], io, w_tb, segs, 0.0, act_cyc).second.f;
        IlReqCtx q;
        q.bound_only = true;
        il_req_run(Mt, Kt, Nt, dtype, fid, *ils[j], io, w_tb, segs, fq[j], act_cyc, q);
        lbq[j] = q.lb;
    });
    std::vector<size_t> order(m);
    for (size_t j = 0; j < m; ++j) {
        order[j] = j;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lbq[a] < lbq[b]; });
    std::atomic<double> best{seed};
    std::atomic<bool> stop{false};
    std::vector<std::optional<std::pair<double, Terms>>> res(m);
    par_for(m, nth, [&](size_t oi) {
        if (stop.load()) {
            return;
        }
        const size_t j = order[oi];
        if (lbq[j] > std::min(best.load() * tie, lim)) {  // in bound order: every later one too
            stop.store(true);
            return;
        }
        IlReqCtx q;
        q.best = &best;
        q.tie = tie;
        q.lim = lim;
        auto r = il_req_run(Mt, Kt, Nt, dtype, fid, *ils[j], io, w_tb, segs, fq[j], act_cyc, q);
        if (!r) {
            return;
        }
        double b = best.load();
        while (r->first < b && !best.compare_exchange_weak(b, r->first)) {
        }
        res[j] = std::move(r);
    });
    const double fin = best.load() * tie;
    std::vector<ReqPick> out;
    for (size_t j = 0; j < m; ++j) {
        if (res[j] && res[j]->first <= fin && res[j]->first < lim) {
            out.push_back(ReqPick{j, res[j]->first, res[j]->second});
        }
    }
    return out;
}

}  // namespace

std::optional<std::pair<double, Terms>> estimate_req(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype,
                                                     const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
                                                     const Segs& segs, double f, double act_cyc) {
    if (!il_applies(cfg)) {
        return std::nullopt;
    }
    IlReqCtx q;
    return il_req_run(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc, q);
}

double req_bound(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid, const Cfg& cfg,
                 Io io, int64_t w_tb, const Segs& segs, double f, double act_cyc) {
    if (!il_applies(cfg)) {
        return 0.0;
    }
    IlReqCtx q;
    q.bound_only = true;
    il_req_run(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc, q);
    return q.lb;
}

namespace {
// P8: lower_bound's terms at AICLK f (F_MAX: lower_bound itself)
double lb_at(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
             const std::string& dtype, const Segs& segs, double f) {
    if (il_applies(cfg) && il_cf_enabled()) {  // ILCF2 (merged into P8's lb_at): the il closed form at f; every
        // term is a + b / f with b >= 0, so the price at any clock <= f is at or above it
        struct NoTail {  // DBK round 19: the barrier tail's bound over the clocks <= f
            NoTail() { t_il_lb = true; }
            ~NoTail() { t_il_lb = false; }
        } no_tail;
        const auto [span, tm] = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, 0.0);
        const auto dt = dispatch_terms(cfg, Nt, w_tb, segs, f);
        const double dd = dt ? dt->disp_bin : 0.0, per = period1d(span, tm.cores, f);  // FIT-3b
        return dd > per ? dd : per;
    }
    const int64_t pcn = cfg.pcn, ibw = cfg.ibw, sh = cfg.sh, sw = cfg.sw;
    const int64_t n = cdiv(Nt, pcn);
    const auto [gx, gy] = cfg.bbox ? *cfg.bbox : bbox(n);
    const int64_t nb = Kt / ibw;
    const bool din = io.din, dout = io.dout;
    const double fk = f * 1e3;
    const double cyc = c2::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, cfg.dst16, cfg.mmb, cfg.th, cfg.tw);  // CMO (DESIGN.md 2.32)
    const double blk = (double(Mt * pcn * ibw) * cyc +
                        blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg.dst16, cfg.mmb, cfg.tw) + C::C_NOCW +
                        (cfg.tra ? cost2d::tra_pass_cycles(double(Mt * ibw)) : 0.0)) / fk;  // NAT-4: transpose_a
    const double comp = double(nb) * blk + (nb >= 2 ? c2::reload_cycles(Mt * pcn, cfg.dst16) / fk : 0.0) +
                        (cfg.bias ? double((Mt / sh) * (pcn / sw)) * cost2d::bias_sub_cycles(double(sh * sw)) / fk
                                  : 0.0);  // NAT: the bias pass per subblock
    const int64_t atb = in0_pb(cfg);  // (PK: th-row pages)
    const int64_t B0 = in0_pages(cfg, Mt, ibw) * atb;
    double r0, L0;
    if (din) {
        r0 = std::min(double(atb) * f / in0_page_cyc(cfg),
                      8 * C::CH_PG_GBPS * c2::in0_bank_balance(in0_rows(cfg, Mt), Kt, ibw, nb));
        L0 = noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, f);  // PIN-1 (DESIGN.md 2.48): at the clock f
    } else {
        r0 = double(atb) * f / in0_l1_page_cyc(cfg);
        L0 = noc::at_clock_us(C::L_PAGE_L1, 0.0, f);
    }
    const double rd0 = double(B0) / (r0 * 1e3);
    const double H = cfg.corner ? double(span_hops(gx, gy)) : C::H_WRONG;
    const double mc0 = c2::mcast_us(double(in0_mc_bytes(cfg, Mt, ibw)), int64_t(gx) * gy - 1, H, f, 0.0);  // no MC_2S term (a bound)
    // the in0 chain's bound: with the prefetch (3 slots) its reads stream (L0 + nb rd0), else each block serializes
    // read and multicast; never below nb multicasts
    double s0 = cfg.nslot0 > 2 ? L0 + double(nb) * rd0 : double(nb) * (L0 + rd0 + mc0);
    s0 = std::max(s0, double(nb) * mc0);
    std::optional<double> req;
    if (NOC1D && C::IN1_CH_SHARE) {  // the request alone (no in0 residual): a lower bound on in1_req_us
        req = C::C_ISS1_REQ / (f * 1e3);  // FIT2: the reader's issue per request (K), a bound on any request time
    }
    const auto [rd1c, rd1ch, nr] = in1_block_us(cfg, pcn, n, Nt, ibw, w_tb, segs, f, 0.0, req, true);
    (void)nr;
    double s1 = double(nb) * std::max(noc::at_clock_us(C::L_RD_IN1, noc::G_DOOR_NS, f) + rd1c, rd1ch);
    if (il_applies(cfg)) {  // NTP: every bank's bytes at the read's rate bound, its highest at F_MAX
        s1 = double(Kt * Nt * w_tb) / 8.0 / (il_rate(*cfg.geo, Nt, pcn, w_tb, Kt, f) * fk);
    }
    const int64_t nsub = (Mt / sh) * (pcn / sw);
    const double osc = cfg.osc();
    const auto [w, door_cyc] = out_writer(Mt, Nt, double(sh * sw) * osc, osc, dout, n, &cfg, &segs, w_tb, f);
    // each chain alone bounds the span (maxed, never summed): compute; the in0 chain + the last block; the strip
    // reads + the last block; nb - 1 blocks + the writer (its subblocks one at a time, or the doors' paced phase)
    // (NAT20: a row-major output's writer is priced on its subblock rows, not the tiled writer: left out of the bound)
    const double span = std::max({comp, s0 + blk, s1 + blk,
                                  cfg.rm ? 0.0 : double(nb - 1) * blk + std::max(double(nsub) * w, door_cyc) / fk});
    const auto dt = dispatch_terms(cfg, Nt, w_tb, segs, f);
    const double d = dt ? dt->disp_bin : 0.0;  // FLR
    const double per = period1d(span, uint32_t(n), f);  // FIT-3b
    return d > per ? d : per;
}

// P8 (DESIGN.md 2.39): whether the estimate is certainly above thr: the bound at the clock the estimate's activity
// would give at T = thr. lb_at falls with f and the clock rises with T, so h(T) = lb_at(clock(busy / T)) falls; the
// estimate's T (its solve's T(f) >= lb_at(f) at an f with clock(busy / T) >= f) is at or above h's fixed point, which
// is above thr when h(thr) > thr. busy: simulate's (neither the clock nor the schedule enters it)
bool lb_above(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid, const Cfg& cfg,
              Io io, int64_t w_tb, const Segs& segs, double thr) {
    if (!(thr < INF)) {
        return false;
    }
    const int64_t pcn = cfg.pcn, ibw = cfg.ibw, sh = cfg.sh, sw = cfg.sw;
    const int64_t n = cdiv(Nt, pcn), nb = Kt / ibw;
    const std::string dt = dtype.empty() ? c2::tb_name(w_tb) : dtype;
    const double cyc = c2::eff_pair_cycles(dt, sh, sw, fid, w_tb, ibw, cfg.dst16, cfg.mmb, cfg.th, cfg.tw);
    const double cblk = blk_fixed_cycles(dt, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg.dst16, cfg.mmb, cfg.tw);
    const double rl_cyc = nb >= 2 ? c2::reload_cycles(Mt * pcn, cfg.dst16) : 0.0;
    // the activity exactly as simulate counts it (its il branch weights the busy cycles by the FPU duty, NTP): a larger
    // busy here would give a lower clock and a bound above the estimate (INT4: il candidates pruned below thr)
    const double per_core = double(Mt * pcn * Kt) * cyc + double(nb) * (cblk + C::C_NOCW) + rl_cyc;
    double busy;
    busy = busy_1d(dt, fid, il_applies(cfg), sh, sw, n, per_core, double(c2::mv_pair_cycles(fid, cfg.th, cfg.tw) * Mt * pcn * Kt),
                   double(cfg.atbv()), cfg.th);
    const int64_t A_b = in0_rows(cfg, Mt) * Kt * in0_pb(cfg), W_b = Kt * Nt * w_tb;  // (PK: th-row pages)
    const double O_b = out_bytes(cfg, Mt, Nt);
    const int64_t W_dram = cfg.l1b ? 0 : W_b, W_noc = cfg.l1b ? W_b : 0;
    busy += clk::k_dram_b() * (double(W_dram + (io.din ? A_b : 0)) + (io.dout ? O_b : 0.0));
    busy += clk::k_noc_b() * (double(A_b + (io.din ? 0 : A_b) + W_noc) + (io.dout ? 0.0 : O_b));
    busy += io.dout ? out_wreq_busy_1d(Mt, Nt, pcn, cfg) : 0.0;  // (NAT25: as simulate)
    const double f = clk::clock(dtype, fid, busy / (thr * 1e3), cfg.dst16);
    return lb_at(Mt, Kt, Nt, fid, cfg, io, w_tb, dtype, segs, std::min(f, C::F_MAX)) > thr;
}
}  // namespace

double lower_bound(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
                   const std::string& dtype, const Segs& segs) {
    return lb_at(Mt, Kt, Nt, fid, cfg, io, w_tb, dtype, segs, C::F_MAX);
}

// The measured tie preference (DESIGN §2.0 "Ties": 1D tt sender, 2 in1 slots, then placement, then fewer cores): among
// prices within TIE, the larger tuple wins. The placement key is door_fluid at DOOR_REF_BCLK (N13 / N14)
std::tuple<bool, bool, int64_t, int64_t> pref(const Cfg& c, int64_t w_tb, const Segs* segs) {
    double door = 0.0;
    if (w_tb && segs && !segs->empty() && c.geo && !c.w_interleaved) {
        // FIT2: each request's channel time beyond its bytes is the door's measured per-read floor less those bytes at
        // the channel rate (PRV-10, noc::door_read_floor; 0 from 576 B up), at the smallest piece (one tile)
        const double ra = std::max(0.0, noc::door_read_floor(double(w_tb)) - double(w_tb) / DOOR_REF_BCLK);
        door = door_fluid(*c.geo, c.Nt, c.pcn, w_tb, *segs, c.place, c.corner, DOOR_REF_BCLK, cost::py_round(ra, 2), 0);
    }
    return {!c.in0_amm, c.nslot1 == 2, -int64_t(std::nearbyint(door)), -int64_t(c.n)};
}

// FIT2 (DESIGN.md 2.48 piece 9): HRV2's column model puts die column X at physical X + 1 below 6 and X + 4 from 6 (6
// west columns, then 10, 11, ...). A die's harvest leaves 5, 6 or 7 west columns; the variants re-map the view's
// columns to 5 west (X + 1 below 5, X + 5 from 5) and 7 west (X + 1 below 7, X + 4 from 7), the same die columns X
static bool hmargin_enabled() { return debug::get_or("1D_HMARGIN", "1") != "0"; }
static std::vector<int> hmargin_wests() {
    const auto v = debug::get_or("1D_HMARGIN", "57");
    std::vector<int> w;
    for (char ch : v) {
        if (ch == '5' || ch == '7') {
            w.push_back(ch - '0');
        }
    }
    return w;
}
static std::vector<std::vector<int>> west_variants(const std::vector<int>& px) {
    std::vector<std::vector<int>> out;
    for (const int west : hmargin_wests()) {
        std::vector<int> v;
        for (const int p : px) {
            const int X = p <= 6 ? p - 1 : p - 4;  // the die column on the 6-west model
            v.push_back(X < west ? X + 1 : X + (west == 5 ? 5 : 4));
        }
        if (v.back() <= 16 && v != px) {
            out.push_back(std::move(v));
        }
    }
    return out;
}

std::optional<Choice> choose(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid,
                             Io io, std::pair<uint32_t, uint32_t> grid, int64_t budget, int64_t w_tb,
                             std::optional<double> bound, double act_cyc, const CandKw& kw_in) {
    CandKw kw = kw_in;
    if (!kw.segs || kw.segs->empty()) {
        Segs s;
        for (const auto& x : c2::strip_segments(Nt)) {
            s.push_back(x);
        }
        kw.segs = s;
    }
    const Segs& segs = *kw.segs;
    std::vector<std::pair<double, Cfg>> cands;
    for (auto& c : candidates(Mt, Kt, Nt, fid, w_tb, grid, budget, kw)) {
        cands.emplace_back(0.0, std::move(c));
    }
    // PLAN2 (DESIGN.md 2.118): each candidate's bound (a function of the candidate) on the planner's threads
    // (in an order that interleaves the slice layouts, so the threads fill different layouts' memos at once)
    std::vector<size_t> perm(cands.size());
    {
        std::map<std::tuple<int64_t, int, bool>, size_t> rank;
        std::vector<size_t> r(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            const auto& c = cands[i].second;
            r[i] = rank[{c.pcn, int(c.place), c.corner}]++;
            perm[i] = i;
        }
        std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return r[a] < r[b]; });
    }
    plan_pool::par_for(cands.size(), [&](size_t k) {
        const size_t i = perm[k];
        cands[i].first = lower_bound(Mt, Kt, Nt, fid, cands[i].second, io, w_tb, dtype, segs);
    });
    // branch and bound (DESIGN §2.0 "Search"): candidates in lower_bound order, priced until the next bound passes the
    // best x (1 + TIE); lb_above skips one whose bound at its own activity's clock already passes it (P8, §2.39)
    std::stable_sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::optional<Choice> best;
    const double lim = bound.value_or(INF);
    const double tie = 1.0 + TIE;
    // IBW round 11: the in-place il candidates are priced by the request-level read (il_req_refine) after the others
    // (their fluid lower_bound is no bound on it); 1D_ILR=0: every candidate by the fluid price, as before
    const bool req = il_req_enabled() && !il_cf_enabled();  // ILCF2: the closed form prices il in the B&B
    // ILCF2 (DESIGN.md 2.33 round 13): il candidates whose closed-form prices tie (the read is the door channel's bound
    // on most layouts) are ordered by the direction of the mechanism the bound leaves out (the doors starve together at
    // block turnovers and on request head-of-line, both growing with each reader's per-block burst): the smallest
    // per-reader burst per block (ibw x pcn tiles), then more readers, then _pref
    // FITTED (a modelling choice validated against data, not derived): burst-first was chosen over _pref's order on
    // the two-NoC simulator (8 harvests) and the 16 measured configs (fp_model/ibw/ilcf/tie.py; device check 272230)
    const bool il_cf = il_cf_enabled();
    auto prefer = [&](const Cfg& c, const Cfg& b) {
        if (il_cf && il_applies(c) && il_applies(b)) {
            const int64_t bc = int64_t(c.ibw) * int64_t(c.pcn), bb = int64_t(b.ibw) * int64_t(b.pcn);
            if (bc != bb) {
                return bc < bb;
            }
            if (c.n != b.n) {
                return c.n > b.n;
            }
        }
        return pref(c, w_tb, &segs) > pref(b, w_tb, &segs);
    };
    std::vector<const Cfg*> ils;
    std::vector<char> is_il(cands.size(), 0);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (req && il_applies(cands[i].second)) {
            ils.push_back(&cands[i].second);
            is_il[i] = 1;
        }
    }
    // a candidate's price: its estimate (and the harvest margin's variants, below), a function of the candidate
    auto price = [&](const Cfg& c) {
        auto r = estimate(Mt, Kt, Nt, dtype, fid, c, io, w_tb, segs, 0.0, act_cyc);
        // FIT2 (DESIGN.md 2.48 piece 9): the harvest margin where its loss was measured: a sub-device candidate reading
        // prepared strips in a placement other than Near (289930: sub86o prep blind 31 % slower on the 7-west die, 3 %
        // faster on 6-west; Near the same on both). Its price on HRV2's column model (6 west columns) and on its 5- and
        // 7-west variants (placed on the model, routed on the variant), the largest; planning stays harvest-free; the
        // model price's terms are kept. Full-die candidates keep the model (the variant over-prices full-die near
        // layouts, piece 8). Debug hook 1D_HMARGIN=0: off; =5 / =7: one variant (A / B only)
        if (c.subdev && !c.w_interleaved && c.place != Place::Near && c.geo && c.geo->phys_x && hmargin_enabled()) {
            for (const auto& px : west_variants(*c.geo->phys_x)) {
                Cfg cv = c;
                cv.geo->place_x = cv.geo->phys_x;  // placed on the model, routed on the variant
                cv.geo->phys_x = px;
                r.first = std::max(r.first, estimate(Mt, Kt, Nt, dtype, fid, cv, io, w_tb, segs, 0.0, act_cyc).first);
            }
        }
        return r;
    };
    // PLAN2 (DESIGN.md 2.118): the prices computed ahead on the planner's threads (plan_pool::Ahead), the walk below as
    // before
    std::vector<size_t> ord;  // the candidates the walk prices (the il ones go to il_req_refine), in bound order
    std::vector<size_t> pos(cands.size(), 0);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!is_il[i]) {
            pos[i] = ord.size();
            ord.push_back(i);
        }
    }
    plan_pool::Ahead<std::pair<double, Terms>> ahead(
        ord.size(), [&](size_t k) { return price(cands[ord[k]].second); }, [&](size_t k) { return cands[ord[k]].first; },
        [](const std::pair<double, Terms>& r) { return r.first; }, lim, tie);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (is_il[i]) {
            continue;
        }
        const auto& [lb, c] = cands[i];
        if (lb >= (best ? best->t * tie : lim)) {
            break;
        }
        if (lb_above(Mt, Kt, Nt, dtype, fid, c, io, w_tb, segs, best ? best->t * tie : lim)) {
            continue;  // P8: priced above the threshold at any clock it can run at
        }
        auto [t, tm] = ahead.take(pos[i]);
        if (!best || t < best->t / tie || (t <= best->t * tie && prefer(c, best->cfg))) {
            best = Choice{t, c, tm};
        }
    }
    ahead.finish();
    if (!ils.empty()) {
        for (const auto& p :
             il_req_refine(Mt, Kt, Nt, dtype, fid, io, w_tb, segs, act_cyc, ils, best ? best->t : INF, lim, tie)) {
            const Cfg& c = *ils[p.i];
            if (!best || p.t < best->t / tie ||
                (p.t <= best->t * tie && pref(c, w_tb, &segs) > pref(best->cfg, w_tb, &segs))) {
                best = Choice{p.t, c, p.tm};
            }
        }
    }
    if (best && best->t >= lim) {
        return std::nullopt;
    }
    return best;
}

// ------------------------------------------------------------------------------------------- tt-metal's 1D config
std::optional<TtKey> parse_tt(const std::string& key) {
    std::istringstream is(key);
    std::vector<std::string> p;
    for (std::string s; is >> s;) {
        p.push_back(s);
    }
    if (p.empty() || p[0] != "1d_in0") {
        return std::nullopt;
    }
    TtKey k;
    const auto g = p.at(1).substr(1);
    const auto gxp = g.find('x');
    k.grid = {uint32_t(std::stoul(g.substr(0, gxp))), uint32_t(std::stoul(g.substr(gxp + 1)))};
    const auto sb = p.at(3).substr(2);
    const auto sxp = sb.find('x');
    k.sub = {uint32_t(std::stoul(sb.substr(0, sxp))), uint32_t(std::stoul(sb.substr(sxp + 1)))};
    k.ibw = uint32_t(std::stoul(p.at(2).substr(3)));
    k.pcn = uint32_t(std::stoul(p.at(4)));
    return k;
}

Cfg tt_cfg(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& key) {
    const auto k = parse_tt(key);
    if (!k) {
        throw std::invalid_argument("cost1d::tt_cfg: not a 1d_in0 key");
    }
    const int64_t n = cdiv(Nt, k->pcn);
    const int64_t nb = Kt / k->ibw;
    const uint32_t d = nb > 1 ? 2 : 1;
    Cfg c;
    c.pcn = k->pcn;
    c.n = n;
    c.bbox = bbox(n, k->grid);
    c.ibw = k->ibw;
    c.sh = k->sub.first;
    c.sw = k->sub.second;
    c.pad = false;
    c.in0_amm = false;
    c.corner = false;
    c.nslot0 = d;
    c.nslot1 = d;
    c.Mt = Mt;
    c.Nt = Nt;
    c.w_interleaved = true;
    c.place = Place::Blind;
    return c;
}

// ---------------------------------------------------------------------------------------------------------- planner
// AMM_1D: a process environment switch (not a _debug.py hook): "0" takes the 1D mode out of the planner; default "1"
bool enabled() {
    const char* v = std::getenv("AMM_1D");
    return v == nullptr || std::string(v) == "1";
}

std::optional<Choice> plan(const WeightLayout& w, const cost::CostEpi& epi, std::optional<uint32_t> cb_room,
                           uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, bool w_interleaved,
                           uint32_t th, bool in_sharded, unsigned tiny) {
    const int64_t Mt = cdiv(M, th);
    // (NAT7: one row tile too where no BANDS / GATHER reads the call: tiny tiles, an L1-sharded input)
    if (!(mt_min(w, epi.tra || epi.rm || th != 32 || in_sharded) <= Mt && Mt <= MT_MAX) || w.Kt < 1) {
        return std::nullopt;
    }
    CandKw kw;  // dict(places=PLANNER_PLACES) + _cand_kw() + geo + w_interleaved + epi_kw
    // _cand_kw: the experiment switches AMM_1D_IN0=tt|amm, AMM_1D_CORNER=0|1, AMM_1D_IBW, AMM_1D_PLACE, AMM_1D_NS1,
    // AMM_1D_SUB=HxW (read when a call signature is planned)
    auto env = [](const char* n) -> std::string {
        const char* v = std::getenv(n);
        return v == nullptr ? std::string{} : std::string(v);
    };
    if (const auto v = env("AMM_1D_IN0"); v == "tt" || v == "amm") {
        kw.in0s = {v == "amm"};
    }
    if (const auto v = env("AMM_1D_CORNER"); v == "0" || v == "1") {
        kw.corners = {v == "1"};
    }
    if (const auto v = env("AMM_1D_IBW"); !v.empty()) {
        kw.ibw_only = uint32_t(std::stoul(v));
    }
    if (const auto v = env("AMM_1D_PLACE"); v == "blind" || v == "near" || v == "rows") {
        kw.places = {v == "rows" ? Place::Rows : (v == "near" ? Place::Near : Place::Blind)};
    }
    if (const auto v = env("AMM_1D_NS1"); !v.empty()) {
        kw.ns1_only = uint32_t(std::stoul(v));
    }
    if (const auto v = env("AMM_1D_SUB"); !v.empty()) {
        const auto x = v.find('x');
        kw.sub_only = std::make_pair(uint32_t(std::stoul(v.substr(0, x))), uint32_t(std::stoul(v.substr(x + 1))));
    }
    kw.segs = weight_segments(w);
    const auto g = cost::geometry(w);
    kw.geo = Geo{cost::east_anchor_of(w), int(w.gx), int(w.gy), g.phys_x, int(w.oy)};
    kw.subdev = w.subdev;
    // an in-place DRAM-interleaved weight on one die is read tile by tile (layout_kind "interleaved")
    kw.w_interleaved = w_interleaved || w.il || (w.out_perm != 0 && w.num_devices == 1);
    kw.dst16 = !hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: a caller's bf16 Dst (priced activity)
    kw.il = w.il;
    kw.trb = w.trb;
    kw.mmb = w.ttr && w.tr_tiles();  // NWT R2: transposed-tile storage: matmul_block priced
    // NAT8 (DESIGN §2.73): 32x16 weight tiles: matmul_block on the LLK's in1 32x16 MOP (whole subblocks), [32, 16] output
    // tiles (half a 32x32 tile's bytes per page)
    kw.tw = w.tw;
    kw.mmb = kw.mmb || w.tw != 32;
    kw.trb8 = trb8_weight(w);  // BLK (DESIGN.md 2.46)
    kw.tra = epi.tra;        // NAT-4
    kw.rm = epi.rm;          // NAT12b
    kw.rm_wb = epi.rm && !w.il ? w.out_perm : 0;  // NAT20: the 1D writer's column map (an il read is natural, N14)
    kw.l1b = w.l1_banks;     // NAT-4
    kw.l1shr = w.l1_shr;
    kw.l1shc = w.l1_shc;
    if (kw.tra) {
        kw.in0s = {false};
    }
    const double osc = hw::out_scale(epi.act, epi.odt) * double(w.tw) / 32.0;  // (NAT8: [32, 16] output tiles)
    if (hw::is_pair(epi.act) || osc != 1.0) {
        kw.pair = hw::is_pair(epi.act);
        kw.oscale = osc;
        kw.ocb = uint32_t(2048 * osc);
    }
    kw.atb = hw::dt_tile_bytes(epi.idt, 32);  // the activation's bytes per page (NAT)
    kw.bias = epi.bias && !hw::is_pair(epi.act);  // NAT: 1D fuses a bias (not with SwiGLU)
    kw.bias_tb = hw::dt_tile_bytes(epi.bdt, 32) * w.tw / 32;  // (NAT8: a bias in the output's [32, tw] tiles)
    // FAB (DESIGN.md 2.41 item 4): under the fabric bit, with a DRAM activation, the dedicated in0 sender is offered
    // (debug hook 1D_DED=0: not offered, A / B only)
    kw.ded = fabric_bit() && !in_l1 && debug::get_or("1D_DED", "1") != "0";
    if (in_sharded) {  // NAT7: the shards read by the tt sender's TensorAccessor (one reader: priced as L1 pages)
        kw.in0s = {false};
        kw.ded = false;
    }
    // PK (DESIGN.md 2.103): the same call on 32-row tiles (the amm sender stacks th-row pages, mm_fast.h's row MOP,
    // the writer splits the output; mode1d_program.cpp): the 32-row candidates of ceil(Mt / pk) tile rows with the
    // sender's th-row pages and the writer's th-row pages priced (Cfg::pk); compared with the th-row program's by price
    std::optional<CandKw> kwp;
    if (th != 32 && (tiny & 2u) && !in_sharded && !out_l1) {
        kwp = kw;
        kwp->pk = 32 / th;
        kwp->pk_mt = uint32_t(Mt);
        kwp->pk_pb = hw::dt_tile_bytes(epi.idt, th);
        kwp->pk_ob = hw::out_tile_bytes(th, epi.odt);
        kwp->in0s = {true};
        kwp->ded = false;
    }
    if (th != 32) {  // NAT7: tt-metal's tiny tiles (Planner::tiny2d_ok decides; th-row bytes, matmul_block's tiny pair)
        kw.th = th;
        kw.atb = hw::dt_tile_bytes(epi.idt, th);
        kw.ocb = hw::out_tile_bytes(th, epi.odt);
        kw.oscale = osc * double(th) / 32.0;
        kw.mmb = true;
        kw.bias = epi.bias && !hw::is_pair(epi.act);  // TINY2 (NAT7-3): the bias fused in th-row tiles
        kw.bias_tb = hw::dt_tile_bytes(epi.bdt, th);
        kw.in0s = {false};
        kw.ded = false;
    }
    const uint32_t budget = cb_room ? std::min(L1_CB_BUDGET, *cb_room) : L1_CB_BUDGET;  // cb_budget2d
    const double acy = hw::act_cyc_arg(epi.act, w.tw == 32 ? 0 : hw::act_half_t16(epi.act));  // (NAT8: faces 0-1)
    std::optional<Choice> best;
    if (th == 32 || (tiny & 1u)) {
        best = choose(Mt, w.Kt, w.Nt, cost::dtype_name(w), cost::fid_name(w.fidelity), Io{!in_l1, !out_l1}, {w.gx, w.gy},
                      budget, w.tb, bound, acy, kw);
    }
    if (kwp) {  // PK: only below the th-row program's price (a tie keeps the th-row program)
        // TINY17 (DESIGN.md 2.97 TINY17): where the th-row program takes the call (under the bound: the other modes'
        // best), PK replaces it without the compute test (Cfg::pk_rep; debug hook PK_REP=0: the test always)
        kwp->pk_rep = best.has_value() && debug::get_or("PK_REP", "1") != "0";
        const auto pb = best ? std::optional<double>(bound ? std::min(*bound, best->t) : best->t) : bound;
        auto p = choose(cdiv(Mt, kwp->pk), w.Kt, w.Nt, cost::dtype_name(w), cost::fid_name(w.fidelity),
                        Io{!in_l1, !out_l1}, {w.gx, w.gy}, budget, w.tb, pb, acy, *kwp);
        // TINY18 (DESIGN.md 2.97 TINY18): TINY16's test is the call's in the block depth too (TINY16 made it the call's in
        // the slice width: pk_pcn0). Per candidate it is not monotone in ibw: a shallow block's compute holds its
        // per-block cost (the 1 x 1 subblock's pack with L1 accumulation each K block: 86 / 43 cycles a tile at ibw 1 / 2
        // against 23-25 at 4-16), so the shallow, slower depths pass and the deeper, faster ones fail (QB2 300121:
        // g_t16_m192_k8192_n16384_bf4 p5i2 335.8 us over tt's ibw 8 323.5; g_t8_m128_k512_n16384_bf4 p5i1 44.93 over
        // BANDS 42.19). So where a candidate passes (PK takes the call, as before), PK's pick keeps its slice (pcn,
        // subblock: the test's choice) and every block depth of that slice is priced without the test (Cfg::pk_rep), the
        // cheaper taken. Debug hooks PK_CALL=0: the per-candidate test (TINY16-17); PK_CALL=free: every slice too (A / B
        // only: the 1 x 1 subblock's compute is priced above the wider subblocks' where the time is flat in the shape,
        // TINY16 298801, so a slice change on a few % of price is a close call: QB2 g_t16_m256_k512_n16384_bf4 p5i4 ->
        // p6i4 1 x 2 priced 0.976, measured 1.008). Galaxy (section 4 TINY18-1): the Galaxy contour is the 75 W one on
        // every Galaxy, while bh_110a_sc16 now mixes TDP limits (6 h max chip power 54-195 W); at ~160 W (a07u20) the
        // price's clock is ~0.8 GHz against ~1.2, so a deeper block's saving is over-valued (300739:
        // g_t16_m192_k2048_n8192_bf16 p3i2 -> p3i8 1.045 of the head there, 0.877 on a 75 W node). So on a Galaxy the
        // rule applies only with a pinned clock (every die: the price's clock is the real one); hook PK_CALL=glx: on a
        // Galaxy unpinned too (A / B only)
        const std::string pkc = debug::get_or("PK_CALL", "1");
        const bool pk_call_here = !cost::galaxy() || clk::flat_pin().has_value() || pkc == "glx" || pkc == "free";
        if (p && !kwp->pk_rep && pkc != "0" && pk_call_here) {
            auto kwc = *kwp;
            kwc.pk_rep = true;
            if (pkc != "free") {
                kwc.pcn_only = uint32_t(p->cfg.pcn);
                kwc.sub_only = std::make_pair(uint32_t(p->cfg.sh), uint32_t(p->cfg.sw));
            }
            auto q = choose(cdiv(Mt, kwc.pk), w.Kt, w.Nt, cost::dtype_name(w), cost::fid_name(w.fidelity),
                            Io{!in_l1, !out_l1}, {w.gx, w.gy}, budget, w.tb, pb, acy, kwc);
            if (q && q->t < p->t) {
                p = std::move(q);
            }
        }
        if (p && (!best || p->t < best->t)) {
            best = std::move(p);
        }
    }
    return best;
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
