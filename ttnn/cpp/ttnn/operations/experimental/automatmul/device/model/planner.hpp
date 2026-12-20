// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The planner (port of _bands.AutoMatmulWeight.plan / plan2d / _plan_others and _rowsmode.estimate): every BANDS
// (P, cs, ks) and variant bounded and priced in order of the bound (BandsPlanner), the 2D chunked plan (cost2d::plan)
// and ROWS after the most promising BANDS candidate, bounded by the best time so far; the kept "2D at one tile per
// core" rule; forced modes. Plans and 2D plans are cached per weight, call epilogue and CB room as the Python caches
// them. The 1D candidate (_mode1d.plan, cost1d.hpp) is priced in plan_others when AMM_1D is on (default) and by a forced
// "1D" plan; `one_d` can replace it (a hook for tests).
//
// The walk (plan()): it prices no term itself. Each mode's model returns the candidate's period in us at its own solved
// clock: BANDS cost_bands::estimate_plan (cost_bands_sim.cpp), 2D cost2d::plan, 1D cost1d::plan, ROWS rows_estimate;
// the cheapest wins (DESIGN §2.0 "Pricing rule").
// Order and bound: every feasible BANDS (P, cs, ks, variant) is built and given a lower bound (lower_bound: compute,
// streams and writer at the highest clock the TDP allows); the jobs are visited in bound order, 2D / 1D / ROWS
// (plan_others) are priced after the first, and the walk stops once a bound reaches best x (1 + TIE). Where the bound
// is valid this is the exhaustive search's pick (DESIGN §2.0 "Search", §2.1). PRV (DESIGN §2.42): every BANDS bound is
// at or below its estimate (the multicast term is the estimate's less its factors >= 1; debug builds assert it on each
// priced job), checked over every candidate of the release suite. The models' own candidate searches (cost2d::plan,
// cost1d::plan) take the best time so far as their bound.
// Ties: TIE = 5e-4 (plan_bands.hpp), the clock solve's resolution: prices within it are decided by measured preference
// (vpref / wr_tie / l1b_tie). DESIGN §2.0 "Ties".
// Mode rules (DESIGN §2.1): BANDS only up to BANDS_MAX_M unless forced; 1D for Mt in [mt_min, MT_MAX]; ROWS not for
// tile-by-tile weights, transpose_a or a sub-device; the kept "2D at one tile per core" rule (below).

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "cost1d.hpp"
#include "cost2d.hpp"
#include "plan_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

struct PlanC {
    std::string mode;  // "BANDS" | "2D" | "ROWS" | "1D"
    double t_us = 0;
    // TINY12 (DESIGN.md 2.97): a BANDS plan's price in the BANDS scope (hw::BandsHeadScope), for the comparisons of one
    // BANDS plan with another (t_us is its cross-mode price: re-priced outside the scope on th-row tiles); < 0: t_us
    double t_bands = -1;
    uint32_t tile_h = 32, Mt = 0, blocks = 1, P = 1, cs = 1, ks = 1;
    std::optional<BandsVariant> variant;
    std::vector<cost2d::Chunk> chunks;  // 2D
    std::optional<cost1d::Cfg> cfg1d;   // 1D
    // USE2 (DESIGN.md 2.51): the price's terms as its model reports them, for last_info()["terms"] (names and units per
    // mode: README "Logging, stats and last_info"); reported only, never read by the planner
    std::vector<std::pair<std::string, double>> terms;
};
// TINY12: the price a BANDS-vs-BANDS comparison reads (t_bands where set, else t_us)
inline double bands_price(const PlanC& p) { return p.t_bands >= 0 ? p.t_bands : p.t_us; }
// USE2: a 2D chunk's / a 1D choice's reported terms (name prefix: "" for one chunk, "chunk<i>." for several)
void add_terms(std::vector<std::pair<std::string, double>>& out, const cost2d::Terms& t, const std::string& prefix = "");
void add_terms(std::vector<std::pair<std::string, double>>& out, const cost1d::Terms& t);

// force: monostate (planner's choice), "BANDS" | "2D" | "1D" | "ROWS" | "P<P>c<cs>k<ks>", or a band count
using Force = std::variant<std::monostate, std::string, uint32_t>;

class Planner {
public:
    Planner(const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room);
    // -> (pick, candidates); throws std::invalid_argument where the Python raises ValueError
    std::pair<PlanC, std::vector<PlanC>> plan(
        uint32_t M, std::optional<uint32_t> th, const Force& force, bool in_l1, bool out_l1);
    std::optional<PlanC> plan2d(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound);
    // NAT: the 2D plan reading an L1-sharded input in place (shard [in_mh, in_kw] tiles; the tt in0 sender, its
    // TensorAccessor addressing the shards) and writing the output in place (L1-sharded or interleaved, the writers'
    // TensorAccessor): no conversion. nullopt where no 2D configuration fits.
    std::optional<PlanC> plan2d_sharded(uint32_t M, bool out_l1, uint32_t in_mh, uint32_t in_kw);
    std::optional<PlanC> rows(uint32_t M, bool in_l1, bool out_l1);
    // _mode1d.plan (cached as the Python caches it in w._plans): the 1D candidate or nullopt
    // TINY10 (NAT7's 1D, DESIGN.md 2.97): th, the activation's tile height (8 / 16: tt-metal's tiny tiles, tiny1d_ok)
    std::optional<PlanC> plan1d(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, uint32_t th = 32);
    // TINY10: the 1D program on th-row tiles (8 / 16) for this weight and epilogue: whole 64 B pages (bf16 / fp32
    // activation and output), an 8-row tile with a bf16 / fp32 weight (tt-metal's 1D), no bias / SwiGLU / transpose_a /
    // row-major output / fused addcmul / two-tensor input / batched weight / 32x16 weight; 8-row tiles (hook TINY_1D=16:
    // 16-row too, A / B); debug hook TINY_1D=0: none
    bool tiny1d_ok(uint32_t th) const;
    // PK (DESIGN.md 2.102): the 1D on th-row tiles (8 / 16) computed on 32-row tiles (cost1d Cfg::pk): bf16 / fp32
    // activation and output in whole 64 B pages, a 32x32-tile weight, no bias / SwiGLU / transpose_a / row-major output /
    // fused addcmul / two-tensor input / column offset / batched weight (a DRAM output: plan1d). Debug hook TINY_PK=0:
    // not offered (A / B), TINY_PK=force: the only 1D on th-row tiles where it applies (device checks)
    bool pk_ok(uint32_t th) const;
    bool tiny1d_any(uint32_t th) const { return tiny1d_ok(th) || pk_ok(th); }
    // optional replacement of the 1D candidate in plan_others: (M, in_l1, out_l1, bound) -> plan or nullopt
    std::function<std::optional<PlanC>(uint32_t, bool, bool, std::optional<double>)> one_d;
    BandsPlanner& bands() { return bp_; }
    // PRVB2 (DESIGN §2.45): the call's L1-sharded output geometry (cost2d::out_sg_pack; 0: none), set by l1s_choice for
    // its 2D plans' Io (one Planner per call)
    uint64_t out_sg = 0;
    // R2D2 (DESIGN §2.56): the call's L1-sharded input's shard grid (cost2d::Io::in_sg; 0: none), set by l1s_choice
    uint64_t in_sg = 0;
    // NWT R1: sparse_matmul (the weight [E, K, N]; cost2d::plan_sparse): nullopt where no configuration fits
    std::optional<PlanC> plan_sparse(uint32_t M, const cost2d::SparseShape& sp, bool in_l1, bool out_l1);
    // NAT13: an upper bound for the unforced walk (the row-major call's other route, plan_call): candidates priced at or
    // above it are pruned as by a found plan; none below it -> plan() throws std::invalid_argument("no feasible plan")
    std::optional<double> bound0;

private:
    std::vector<PlanC> plan_others(uint32_t M, std::optional<uint32_t> th, bool in_l1, bool out_l1, double bound);
    const WeightLayout& w_;
    CostEpi epi_;
    std::optional<uint32_t> cb_room_;
    BandsPlanner bp_;
    std::map<std::tuple<uint32_t, bool, bool>, std::optional<PlanC>> plans2d_;
    std::map<std::tuple<uint32_t, bool, bool, uint32_t>, std::optional<PlanC>> plans1d_;  // (TINY10: + th)
    std::map<std::tuple<uint32_t, bool, uint32_t, uint32_t>, std::optional<PlanC>> plans2d_sh_;
    cost2d::CandKw cand_kw(bool tt_only) const;
    std::optional<PlanC> plan2d_kw(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, bool tt_only,
                                   uint32_t in_mh, uint32_t in_kw);
};

}  // namespace ttnn::experimental::prim::automatmul::cost
