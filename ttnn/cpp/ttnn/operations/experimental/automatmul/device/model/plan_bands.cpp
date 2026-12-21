// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The BANDS walk (see plan_bands.hpp): candidates (P, cs, ks, variant) are built, given cost::lower_bound, sorted by
// it, and priced by cost::estimate_plan in that order until the next bound reaches best x (1 + TIE) (branch and bound
// on the lower bound, DESIGN §2.0 Search; §2.3). Prices are us at each candidate's own TDP clock fixed point
// (cost_bands_sim.cpp). Ties within TIE go to the measured preference (vpref; DESIGN §2.0 Ties), with the 900 KB twin
// preferred where l1b_tie or wr_tie says so (DESIGN §2.3 Budget, §2.18 R1 / R2). No debug hooks are read here but the
// BANDS scope's (TINY12, hw::bands_scoped: BANDS_XP).

#include "plan_bands.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <tt_stl/assert.hpp>

#include "../amm_guard.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "../bands/bands_geometry.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
// The 900 KB twin budget: shape5's weight-ring budget below the 1400 KB default (DESIGN §2.3 Rings, K1 2026-11-24);
// offered as a priced twin when it changes the shape
constexpr uint32_t L1_BUDGET5_SMALL = 900 * 1024;

Epilogue epilogue(const CostEpi& e) {
    Epilogue x;
    x.act = e.act;
    x.odt = e.odt;
    x.idt = e.idt;
    x.bias = e.bias;
    x.bdt = e.bdt;
    x.rm = e.rm;  // NAT17: the row-major CB in shape5's L1
    return x;
}
}  // namespace

// every K split dividing Kt up to the grid's rows (QKV, DESIGN §2.3 Geometry, §2.18 QKV)
std::vector<uint32_t> ks_choices(uint32_t Kt, uint32_t rows) {
    std::vector<uint32_t> out;
    for (uint32_t d = 1; d <= Kt; ++d) {
        if (Kt % d == 0 && d <= rows) {
            out.push_back(d);
        }
    }
    return out;
}

double py_round(double x, int n) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", n, x);
    return std::strtod(buf, nullptr);
}

// Tie preference (DESIGN §2.0 Ties, measured): onerect > split > aside, then activation on NoC1 (no swap), then spread
// over compact, then the 900 KB twin first or last as small_first says, then (R2D5) GATHER's own sender rule over a
// forced single sender
std::tuple<int, bool, bool, bool, bool> vpref(const BandsVariant& v, bool small_first) {
    const int a = v.act == "onerect" ? 2 : (v.act == "split" ? 1 : 0);
    return {a, !v.swap, !v.compact, v.l1b.has_value() == small_first, v.snd == 0};
}

// R2 (DESIGN §2.3 Budget, §2.18 R2): a tie keeps the 900 KB twin where the full shape's resident activation writes DRAM
// output while its weights stream (wr_delay > 0, WR_CHAN) and the twin's ring is <= 3 laps (nchunk x Ga <= 3 Da)
bool wr_tie(const Detail& det_a, const BandsVariant& v_a, const Detail& det_b, const BandsVariant& v_b) {
    if (v_a.l1b.has_value() == v_b.l1b.has_value()) {
        return false;
    }
    const Detail& full = !v_a.l1b.has_value() ? det_a : det_b;
    const Detail& twin = !v_a.l1b.has_value() ? det_b : det_a;
    if (!(full.Da >= full.NB && twin.Da < twin.NB && full.wr_delay > 0.0)) {
        return false;
    }
    return uint64_t(twin.nchunk) * twin.Ga <= 3 * uint64_t(twin.Da);
}

BandsPlanner::BandsPlanner(const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room) :
    w_(w), epi_(epi), cb_room_(cb_room) {}

std::vector<uint32_t> BandsPlanner::small_budgets(
    uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks) const {
    if (bands::cb_budget5(std::nullopt, cb_room_) <= L1_BUDGET5_SMALL) {
        return {};
    }
    const auto e = epilogue(epi_);
    const auto a = bands::shape5(w_, e, M, P, th, cs, ks, std::nullopt, cb_room_);
    const auto b = bands::shape5(w_, e, M, P, th, cs, ks, L1_BUDGET5_SMALL / 1024, cb_room_);
    if (!b || !a || (a->D == b->D && a->Da == b->Da && a->KCB == b->KCB)) {
        return {};
    }
    return {L1_BUDGET5_SMALL};
}

// R1 (DESIGN §2.3 Budget, §2.18 R1): ties keep the 900 KB shape only where the full shape is a resident weight next to
// a ring activation (K1's measured loss)
bool BandsPlanner::l1b_tie(uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks) const {
    const auto a = bands::shape5(w_, epilogue(epi_), M, P, th, cs, ks, std::nullopt, cb_room_);
    return !a || (a->D >= a->NB && a->Da < a->NB);
}

std::vector<BandsVariant> BandsPlanner::variants(
    uint32_t P, uint32_t cs, uint32_t ks, std::optional<uint32_t> M, std::optional<uint32_t> th) const {
    const bool can_c = P == 1 && cs == 1 && ks == 1 && bands::compact_allowed(w_);
    std::vector<bool> compacts = can_c ? std::vector<bool>{false, true} : std::vector<bool>{false};
    std::vector<BandsVariant> out;
    for (bool comp : compacts) {
        const auto layp = bands::layout_ptr(w_, ks > 1 ? ks : P, cs, comp);
        const auto& lay = *layp;
        if (!lay) {
            continue;
        }
        bool multi = false;
        for (const auto& br : lay->rects) {
            multi = multi || br.rects.size() > 1;
        }
        for (bool sw : {false, true}) {
            if (sw && rd1_split()) {  // KRN RD1_SPLIT: the swapped variant streams the weight on NoC1
                continue;
            }
            if (const int fs = bands_swap_force(); fs >= 0 && int(sw) != fs) {  // TINY4: debug hook BANDS_SWAP (A / B)
                continue;
            }
            for (const char* act : (multi ? std::vector<const char*>{"aside", "onerect"} : std::vector<const char*>{"onerect"})) {
                out.push_back(BandsVariant{sw, act, comp, std::nullopt});
                // R2D5 (DESIGN.md 2.66): GATHER at P >= 3 (the program's rule: up to S_MAX senders per band, a chain)
                // also prices one sender per band (plan="gather:S=1": s_force)
                if (gather_in_ && P >= 3 && gather_prog_enabled()) {
                    out.push_back(BandsVariant{sw, act, comp, std::nullopt, 1});
                }
            }
        }
    }
    if (!M.has_value()) {
        return out;
    }
    std::vector<BandsVariant> all = out;
    for (uint32_t b : small_budgets(*M, P, th, cs, ks)) {
        for (auto v : out) {
            v.l1b = b / 1024;
            all.push_back(v);
        }
    }
    return all;
}

std::optional<Plan> BandsPlanner::build5(
    uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
    const BandsVariant& v) const {
    BuildArgs a;
    a.M = M;
    a.P = P;
    a.th = th;
    a.cs = cs;
    a.ks = ks;
    a.in_l1 = in_l1;
    a.out_l1 = out_l1;
    a.swap = v.swap;
    a.act = v.act;
    a.compact = v.compact;
    a.l1b_kb = v.l1b;
    a.cb_room = cb_room_;
    a.gather_in = gather_in_ && in_l1;  // R2D3
    a.s_force = a.gather_in ? v.snd : 0;  // R2D5
    a.in_kw = a.gather_in ? gather_ikw_ : 0;
    auto pl = build(w_, epi_, a);
    // GRD: a candidate whose activation broadcasts can refuse each other's path reservation >= 2 hops out (K6) is
    // dropped before pricing (DESIGN.md §1.2 K6)
    if (pl && !guard::bands_ok(w_, *pl)) {
        return std::nullopt;
    }
    return pl;
}

std::optional<std::pair<double, Detail>> BandsPlanner::reprice5(
    uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
    const BandsVariant& v) const {
    const hw::BandsHeadScope scope(false);  // TINY12: outside the BANDS scope (a fresh plan: no state carried)
    auto pl = build5(M, P, th, cs, ks, in_l1, out_l1, v);
    if (!pl) {
        return std::nullopt;
    }
    return estimate_plan(w_, epi_, *pl);
}

std::optional<BandsCand> BandsPlanner::estimate5(
    uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
    const std::optional<BandsVariant>& variant, std::optional<double> bound) {
    const hw::BandsHeadScope scope(hw::bands_scoped());  // TINY12: BANDS-vs-BANDS in the BANDS scope
    const VKey key{M, P, th, cs, ks, in_l1, out_l1, variant};
    if (auto it = variants_cache_.find(key); it != variants_cache_.end()) {
        const auto& r = it->second;
        if (!r || !bound || r->t_us < *bound) {
            return r;
        }
        return std::nullopt;
    }
    const auto e = epilogue(epi_);
    const auto sh = bands::shape5(w_, e, M, P, th, cs, ks, std::nullopt, cb_room_);
    if (!sh) {
        variants_cache_[key] = std::nullopt;
        return std::nullopt;
    }
    struct C {
        double lb;
        BandsVariant v;
        Plan pl;
    };
    std::vector<C> cands;
    for (const auto& v : variant ? std::vector<BandsVariant>{*variant} : variants(P, cs, ks, M, th)) {
        auto pl = build5(M, P, th, cs, ks, in_l1, out_l1, v);
        if (pl) {
            const double lb = lower_bound(w_, epi_, *pl);
            cands.push_back(C{lb, v, std::move(*pl)});
        }
    }
    if (cands.empty()) {
        variants_cache_[key] = std::nullopt;
        return std::nullopt;
    }
    std::stable_sort(cands.begin(), cands.end(), [](const C& a, const C& b) { return a.lb < b.lb; });
    const double lim = bound ? *bound : INF;
    std::optional<std::tuple<double, Detail, BandsVariant>> best;
    for (auto& c : cands) {
        if (c.lb >= (best ? std::get<0>(*best) * (1 + TIE) : lim)) {
            break;
        }
        const auto [t, det] = estimate_plan(w_, epi_, c.pl);
        // PRV-1 (DESIGN §2.42): the walk's stop is exact only if no bound exceeds its estimate (debug builds)
        TT_ASSERT(c.lb <= t * (1 + 1e-9), "BANDS lower_bound {} above its estimate {}", c.lb, t);
        const bool sf =
            l1b_tie(M, P, th, cs, ks) || (best && wr_tie(det, c.v, std::get<1>(*best), std::get<2>(*best)));
        if (!best || t < std::get<0>(*best) / (1 + TIE) ||
            (t <= std::get<0>(*best) * (1 + TIE) && vpref(c.v, sf) > vpref(std::get<2>(*best), sf))) {
            best = std::make_tuple(t, det, c.v);
        }
    }
    if (!best) {
        return std::nullopt;
    }
    BandsCand r;
    r.t_us = std::get<0>(*best);
    r.det = std::get<1>(*best);
    r.v = std::get<2>(*best);
    r.th = sh->th;
    r.Mt = sh->Mt;
    r.P = P;
    r.cs = cs;
    r.ks = ks;
    r.l1_kb = bands::shape5(w_, e, M, P, th, cs, ks, r.v.l1b, cb_room_)->l1 / 1024.0;
    r.clk_r = py_round(r.det.clk, 3);
    r.t_bank_r = py_round(r.det.t_bank, 2);
    r.w_end_r = py_round(r.det.w_end, 2);
    r.end_r = py_round(r.det.end, 2);
    variants_cache_[key] = r;
    return r;
}

std::pair<int, std::vector<BandsCand>> BandsPlanner::plan_bands(
    uint32_t M, std::optional<uint32_t> th, std::optional<uint32_t> force_P, bool in_l1, bool out_l1) {
    const hw::BandsHeadScope scope(hw::bands_scoped());  // TINY12: BANDS-vs-BANDS in the BANDS scope
    const auto e = epilogue(epi_);
    const uint32_t Mt32 = (M + 31) / 32;
    struct Job {
        double lb;
        uint32_t P, cs, ks;
        BandsVariant v;
        Plan pl;
        bands::Shape5 sh;
    };
    std::vector<Job> jobs;
    const auto G = w_.live();
    for (uint32_t P = 1; P <= w_.gy; ++P) {
        if (force_P && P != *force_P) {
            continue;
        }
        if (P > 1 && (P - 1) * ((Mt32 + P - 1) / P) >= Mt32) {
            continue;
        }
        for (uint32_t cs : {1u, 2u, 3u}) {
            if (cs > 1) {
                const auto ss = bands::strip_set(w_, cs);
                if ((ss ? ss->size() : 0) <= G.size()) {
                    continue;
                }
            }
            for (uint32_t ks : (P == 1 ? ks_choices(w_.Kt, w_.gy) : std::vector<uint32_t>{1})) {
                if (w_.Kt % ks) {
                    continue;
                }
                const auto sh = bands::shape5(w_, e, M, P, th, cs, ks, std::nullopt, cb_room_);
                if (!sh || (th && sh->th != *th)) {
                    continue;
                }
                for (const auto& v : variants(P, cs, ks, M, th)) {
                    auto pl = build5(M, P, th, cs, ks, in_l1, out_l1, v);
                    if (pl) {
                        const double lb = lower_bound(w_, epi_, *pl);
                        jobs.push_back(Job{lb, P, cs, ks, v, std::move(*pl), *sh});
                    }
                }
            }
        }
    }
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.lb < b.lb; });
    double best = INF;
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> order;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::tuple<double, Detail, BandsVariant, bands::Shape5>> st;
    for (auto& j : jobs) {
        if (j.lb >= best * (1 + TIE)) {
            break;
        }
        const auto [t, det] = estimate_plan(w_, epi_, j.pl);
        // PRV-1 (DESIGN §2.42): the walk's stop is exact only if no bound exceeds its estimate (debug builds)
        TT_ASSERT(j.lb <= t * (1 + 1e-9), "BANDS lower_bound {} above its estimate {}", j.lb, t);
        const auto key = std::make_tuple(j.P, j.cs, j.ks);
        auto it = st.find(key);
        const bool sf = l1b_tie(M, j.P, th, j.cs, j.ks) ||
                        (it != st.end() && wr_tie(det, j.v, std::get<1>(it->second), std::get<2>(it->second)));
        if (it == st.end() || t < std::get<0>(it->second) / (1 + TIE) ||
            (t <= std::get<0>(it->second) * (1 + TIE) && vpref(j.v, sf) > vpref(std::get<2>(it->second), sf))) {
            if (it == st.end()) {
                order.push_back(key);
            }
            st[key] = std::make_tuple(t, det, j.v, j.sh);
        }
        best = std::min(best, t);
    }
    std::vector<BandsCand> cands;
    for (const auto& key : order) {
        const auto& [t, det, v, sh] = st.at(key);
        BandsCand c;
        c.t_us = t;
        c.det = det;
        c.v = v;
        c.th = sh.th;
        c.Mt = sh.Mt;
        std::tie(c.P, c.cs, c.ks) = key;
        c.l1_kb = bands::shape5(w_, e, M, c.P, th, c.cs, c.ks, v.l1b, cb_room_)->l1 / 1024.0;
        cands.push_back(c);
    }
    int pick = -1;
    for (int i = 0; i < int(cands.size()); ++i) {
        if (pick < 0 || cands[i].t_us < cands[pick].t_us) {
            pick = i;
        }
    }
    return {pick, cands};
}

}  // namespace ttnn::experimental::prim::automatmul::cost
