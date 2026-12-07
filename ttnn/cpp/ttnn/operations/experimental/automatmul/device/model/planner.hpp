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

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "cost1d.hpp"
#include "cost2d.hpp"
#include "plan_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

struct PlanC {
    std::string mode;  // "BANDS" | "2D" | "ROWS" | "1D"
    double t_us = 0;
    uint32_t tile_h = 32, Mt = 0, blocks = 1, P = 1, cs = 1, ks = 1;
    std::optional<BandsVariant> variant;
    std::vector<cost2d::Chunk> chunks;  // 2D
    std::optional<cost1d::Cfg> cfg1d;   // 1D
};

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
    std::optional<PlanC> plan1d(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound);
    // optional replacement of the 1D candidate in plan_others: (M, in_l1, out_l1, bound) -> plan or nullopt
    std::function<std::optional<PlanC>(uint32_t, bool, bool, std::optional<double>)> one_d;
    BandsPlanner& bands() { return bp_; }

private:
    std::vector<PlanC> plan_others(uint32_t M, std::optional<uint32_t> th, bool in_l1, bool out_l1, double bound);
    const WeightLayout& w_;
    CostEpi epi_;
    std::optional<uint32_t> cb_room_;
    BandsPlanner bp_;
    std::map<std::tuple<uint32_t, bool, bool>, std::optional<PlanC>> plans2d_, plans1d_;
    std::map<std::tuple<uint32_t, bool, uint32_t, uint32_t>, std::optional<PlanC>> plans2d_sh_;
    std::optional<PlanC> plan2d_kw(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, bool tt_only,
                                   uint32_t in_mh, uint32_t in_kw);
};

}  // namespace ttnn::experimental::prim::automatmul::cost
