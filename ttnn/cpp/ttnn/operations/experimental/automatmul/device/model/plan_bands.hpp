// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The BANDS part of the planner (port of _bands.AutoMatmulWeight.variants / _small_budgets / l1b_tie / estimate5 and
// plan()'s BANDS branch and bound, with _vpref / wr_tie / TIE). Every (P, cs, ks) and variant is built, bounded
// (cost::lower_bound) and priced in order of the bound (cost::estimate_plan); a candidate whose bound is not under the
// best time found is never simulated. Per weight and call epilogue: the caches are the Python's (_variants, _plans).

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

// Relative tie band: the clock solve's resolution (5e-4 GHz), inside which prices are not ordered and vpref decides
// (DESIGN §2.0 Ties). A tolerance choice, not a device constant.
inline constexpr double TIE = 5e-4;
// BANDS only up to M = 256 unless forced: no BANDS measurement above 256 (DESIGN §2.1; §2.22 FIX-2)
inline constexpr uint32_t BANDS_MAX_M = 256;
// TINY (DESIGN.md 2.71): 8-row activation tiles in one band: 16 tile rows (BANDS_MAX_M's 16-row tiles' row count)
inline constexpr uint32_t TINY8_MAX_M = 128;

struct BandsVariant {
    bool swap = false;
    std::string act = "onerect";
    bool compact = false;
    std::optional<uint32_t> l1b;  // KB: the 900 KB twin
    // R2D5 (DESIGN.md 2.66): GATHER's activation senders per band, forced (plan="gather:S=n"); 0: the program's rule
    uint32_t snd = 0;
    bool operator==(const BandsVariant&) const = default;
    auto operator<=>(const BandsVariant&) const = default;
};

struct BandsCand {
    double t_us = 0;
    BandsVariant v;
    Detail det;
    uint32_t th = 32, Mt = 0, P = 1, cs = 1, ks = 1;
    double l1_kb = 0;
    // estimate5's terms as the Python rounds them (chain_price / mlp_price read these)
    double clk_r = 0, t_bank_r = 0, w_end_r = 0, end_r = 0;
};

// Python's round(x, n) (correctly rounded decimal, ties to even)
double py_round(double x, int n);
// K splits the planner prices at P = 1 (QKV _bands.ks_choices): the divisors of Kt that leave every band a grid row
std::vector<uint32_t> ks_choices(uint32_t Kt, uint32_t rows);

// force: nullopt (every P), or one band count
class BandsPlanner {
public:
    BandsPlanner(const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room);
    std::vector<BandsVariant> variants(
        uint32_t P, uint32_t cs, uint32_t ks, std::optional<uint32_t> M, std::optional<uint32_t> th) const;
    std::vector<uint32_t> small_budgets(uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks) const;
    bool l1b_tie(uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks) const;
    std::optional<BandsCand> estimate5(
        uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
        const std::optional<BandsVariant>& variant = std::nullopt, std::optional<double> bound = std::nullopt);
    // plan()'s BANDS candidates (one per (P, cs, ks), its best variant) when no 2D / 1D / ROWS candidate takes part
    // (M <= 32 or a forced BANDS plan): -> (pick index, candidates in the planner's order)
    std::pair<int, std::vector<BandsCand>> plan_bands(
        uint32_t M, std::optional<uint32_t> th, std::optional<uint32_t> force_P, bool in_l1, bool out_l1);
    // TINY12 (DESIGN.md 2.97): estimate5 and plan_bands choose and price in the BANDS scope (hw::BandsHeadScope: the
    // BANDS-vs-BANDS order as before 2.97). reprice5: one chosen plan (P, cs, ks, variant) built afresh and priced
    // outside the scope, for the cross-mode comparison; nullopt where it does not build
    std::optional<std::pair<double, Detail>> reprice5(
        uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
        const BandsVariant& v) const;
    // R2D3 (DESIGN.md 2.62): the call's input is L1-sharded, so a BANDS plan over it is the GATHER program
    // (BuildArgs::gather_in); clears the variant cache when it changes
    // R2D5: ikw, the input's shard width in tiles (GATHER's read runs)
    void set_gather_in(bool on, uint32_t ikw = 0) {
        if (on != gather_in_ || ikw != gather_ikw_) {
            variants_cache_.clear();
        }
        gather_in_ = on;
        gather_ikw_ = ikw;
    }
    bool gather_in() const { return gather_in_; }

private:
    std::optional<Plan> build5(
        uint32_t M, uint32_t P, std::optional<uint32_t> th, uint32_t cs, uint32_t ks, bool in_l1, bool out_l1,
        const BandsVariant& v) const;
    const WeightLayout& w_;
    CostEpi epi_;
    std::optional<uint32_t> cb_room_;
    bool gather_in_ = false;
    uint32_t gather_ikw_ = 0;
    using VKey = std::tuple<uint32_t, uint32_t, std::optional<uint32_t>, uint32_t, uint32_t, bool, bool,
                            std::optional<BandsVariant>>;
    std::map<VKey, std::optional<BandsCand>> variants_cache_;
};

std::tuple<int, bool, bool, bool, bool> vpref(const BandsVariant& v, bool small_first);
bool wr_tie(const Detail& det_a, const BandsVariant& v_a, const Detail& det_b, const BandsVariant& v_b);

}  // namespace ttnn::experimental::prim::automatmul::cost
