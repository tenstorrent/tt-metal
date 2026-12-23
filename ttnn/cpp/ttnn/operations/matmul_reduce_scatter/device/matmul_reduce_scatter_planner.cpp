// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/indestructible.hpp>

#include "kernels/matmul_reduce_scatter_common.hpp"

namespace ttnn::operations::matmul_reduce_scatter::detail {

namespace {

constexpr double kClkHz = 1.35e9;
constexpr double kDramBytesPerS = 400e9;
constexpr double kChunkTie = 0.03;
constexpr std::array<uint32_t, 3> kChunkCandidates{1, 2, 4};
constexpr size_t kMaxPlanMemoEntries = 2048;

uint32_t bf16_tile_bytes() { return tt::tile_size(tt::DataFormat::Float16_b); }
uint32_t fp32_tile_bytes() { return tt::tile_size(tt::DataFormat::Float32); }

std::vector<uint32_t> split_strips(uint32_t n, uint32_t k) {
    const uint32_t base = n / k;
    const uint32_t rem = n % k;
    std::vector<uint32_t> out(k);
    for (uint32_t i = 0; i < k; ++i) {
        out[i] = base + (i < rem ? 1u : 0u);
    }
    return out;
}

std::pair<bool, std::array<std::vector<Piece>, kHalves>> make_pieces(uint32_t blk_rows, uint32_t blk_cols, uint32_t C) {
    const bool along_cols = blk_cols >= blk_rows;
    const uint32_t long_dim = along_cols ? blk_cols : blk_rows;
    const auto strips = split_strips(long_dim, kHalves * C);
    std::array<std::vector<Piece>, kHalves> pieces{std::vector<Piece>(C), std::vector<Piece>(C)};
    uint32_t off = 0;
    for (uint32_t s = 0; s < strips.size(); ++s) {
        const uint32_t h = s / C;
        const uint32_t ch = s % C;
        const uint32_t ln = strips[s];
        pieces[h][ch] = along_cols ? Piece{.pr = blk_rows, .pc = ln, .r0 = 0, .c0 = off}
                                   : Piece{.pr = ln, .pc = blk_cols, .r0 = off, .c0 = 0};
        off += ln;
    }
    return {along_cols, std::move(pieces)};
}

struct OrientResult {
    uint32_t cost = 0;
    uint32_t lm = 1;
    uint32_t ln = 1;
    uint32_t nom_m = 1;
    uint32_t nom_n = 1;
};

OrientResult eval_orient(
    const std::array<std::vector<Piece>, kHalves>& pieces, uint32_t rect_w, uint32_t half_h, Orientation orientation) {
    const uint32_t lm = orientation == Orientation::MOnY ? half_h : rect_w;
    const uint32_t ln = orientation == Orientation::MOnY ? rect_w : half_h;
    uint32_t cost = 0;
    uint32_t nom_m = 1;
    uint32_t nom_n = 1;
    for (uint32_t h = 0; h < kHalves; ++h) {
        uint32_t half_cost = 0;
        for (const Piece& pc : pieces[h]) {
            const uint32_t cm = tt::div_up(pc.pr, lm);
            const uint32_t cn = tt::div_up(pc.pc, ln);
            half_cost += cm * cn;
            nom_m = std::max(nom_m, cm);
            nom_n = std::max(nom_n, cn);
        }
        cost = std::max(cost, half_cost);
    }
    return OrientResult{.cost = cost, .lm = lm, .ln = ln, .nom_m = nom_m, .nom_n = nom_n};
}

uint32_t compute_spill_pages(const Plan& plan) {
    uint32_t step = 1;
    const uint32_t limit = plan.sb_limit();
    for (uint32_t h = 0; h < kHalves; ++h) {
        for (const Piece& pc : plan.pieces[h]) {
            for (uint32_t mi = 0; mi < plan.lines_m; ++mi) {
                const uint32_t cm = mrs::line_extent(pc.pr, plan.lines_m, mi, 0);
                if (cm == 0) {
                    continue;
                }
                for (uint32_t ni = 0; ni < plan.lines_n; ++ni) {
                    const uint32_t cn = mrs::line_extent(pc.pc, plan.lines_n, ni, 0);
                    if (cn == 0) {
                        continue;
                    }
                    const mrs::Subblock sb = mrs::choose_subblock(cm, cn, limit);
                    step = std::lcm(step, sb.h * sb.w);
                }
            }
        }
    }
    return tt::round_up(plan.P, step);
}

uint64_t compute_footprint(const Plan& plan, uint32_t kb_val, bool finish_hold) {
    const uint64_t P = plan.P;
    const uint64_t a = static_cast<uint64_t>(plan.cap_pages(true, kb_val)) * plan.a_tile_bytes;
    const uint64_t w = static_cast<uint64_t>(plan.cap_pages(false, kb_val)) * plan.w_tile_bytes;
    const uint32_t nkb_val = plan.Kt / kb_val;
    uint64_t spill = nkb_val > 1 ? static_cast<uint64_t>(plan.spill_pages) * fp32_tile_bytes() : 0;
    if (finish_hold) {
        spill += static_cast<uint64_t>(plan.spill_pages) * fp32_tile_bytes();
    }
    const auto [fwd, bwd] = landing_pages_per_dir(plan.G, plan.C, plan.ring);
    const uint64_t land = static_cast<uint64_t>(plan.ring ? std::max(fwd, bwd) : (fwd + bwd)) * P;
    const uint64_t bf16 = bf16_tile_bytes();
    return a + w + spill + (static_cast<uint64_t>(plan.d_fin) * P + land) * bf16 + bf16;
}

bool with_modes(Plan& plan, ResidencyMode a_mode, ResidencyMode w_mode, uint32_t kb_val) {
    plan.a_mode = a_mode;
    plan.w_mode = w_mode;
    plan.kb = kb_val;
    plan.footprint = compute_footprint(plan, kb_val, false);
    return plan.footprint <= plan.budget;
}

uint32_t max_divisor_le(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::min(n, cap); d >= 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

bool choose_residency(Plan& plan) {
    const bool inv_is_a = !plan.scatter_rows;
    const bool inv_varies = inv_is_a ? !plan.along_cols : plan.along_cols;
    const bool var_chunk_invariant = inv_is_a ? !plan.along_cols : plan.along_cols;
    plan.a_slabs = (inv_is_a && inv_varies) ? plan.C : 1;
    plan.w_slabs = (!inv_is_a && inv_varies) ? plan.C : 1;
    const uint32_t kb0 = std::min(plan.Kt, 8u);

    auto set_modes = [&](ResidencyMode inv_m, ResidencyMode var_m, uint32_t kb_val) {
        return inv_is_a ? with_modes(plan, inv_m, var_m, kb_val) : with_modes(plan, var_m, inv_m, kb_val);
    };

    const ResidencyMode inv_mode =
        set_modes(ResidencyMode::Call, ResidencyMode::Stream, kb0) ? ResidencyMode::Call : ResidencyMode::Stream;
    ResidencyMode var_mode = ResidencyMode::Stream;
    if (var_chunk_invariant && plan.C > 1 && set_modes(inv_mode, ResidencyMode::Step, kb0)) {
        var_mode = ResidencyMode::Step;
    }
    const std::array<std::pair<ResidencyMode, ResidencyMode>, 3> pairs{
        std::pair{inv_mode, var_mode},
        std::pair{inv_mode, ResidencyMode::Stream},
        std::pair{ResidencyMode::Stream, ResidencyMode::Stream},
    };
    for (const auto& [im, vm] : pairs) {
        for (uint32_t kb_val = plan.Kt; kb_val >= 1; --kb_val) {
            if (plan.Kt % kb_val != 0) {
                continue;
            }
            if (set_modes(im, vm, kb_val)) {
                return true;
            }
        }
    }
    return false;
}

void tune_plan(Plan& plan) {
    if (plan.ring && plan.nkb() == 1 && plan.Kt >= 2) {
        const uint32_t saved_kb = plan.kb;
        const uint32_t half = max_divisor_le(plan.Kt, plan.Kt / 2);
        if (!with_modes(plan, plan.a_mode, plan.w_mode, half)) {
            with_modes(plan, plan.a_mode, plan.w_mode, saved_kb);
        }
    }
    if (plan.ring && plan.C == 1 && plan.nkb() == 2 && plan.P >= 6 && plan.Kt >= 4) {
        const uint32_t saved_kb = plan.kb;
        const uint32_t quarter = max_divisor_le(plan.Kt, plan.kb / 2);
        if (!with_modes(plan, plan.a_mode, plan.w_mode, quarter)) {
            with_modes(plan, plan.a_mode, plan.w_mode, saved_kb);
        }
    }
    if (!plan.ring && plan.d_fin < kLineFinDepth) {
        const uint32_t saved_d_fin = plan.d_fin;
        plan.d_fin = kLineFinDepth;
        if (!with_modes(plan, plan.a_mode, plan.w_mode, plan.kb)) {
            plan.d_fin = saved_d_fin;
            with_modes(plan, plan.a_mode, plan.w_mode, plan.kb);
        }
    }
    // Line end-chip policy (overlap_first_send): kb_end <= Kt / 4 and finish=hold when it fits L1.
    plan.end_kb = plan.kb;
    plan.end_finish_hold = false;
    plan.end_footprint = plan.footprint;
    if (!plan.ring) {
        const uint32_t cap = std::min(plan.kb, std::max(1u, plan.Kt / 4));
        const uint32_t kb_end = max_divisor_le(plan.Kt, cap);
        const uint64_t fp = compute_footprint(plan, kb_end, true);
        if (fp <= plan.budget) {
            plan.end_kb = kb_end;
            plan.end_finish_hold = true;
            plan.end_footprint = fp;
        }
    }
}

struct PlanCandidate {
    Plan plan;
    bool fits = false;
    uint32_t tiles_per_core = 0;
};

PlanCandidate plan_for_c(const PlanInputs& in, uint32_t C) {
    const uint32_t blk_rows = in.scatter_rows ? in.Mt / in.G : in.Mt;
    const uint32_t blk_cols = in.scatter_rows ? in.Nt : in.Nt / in.G;
    const uint32_t rect_w = in.gx - 1;
    const uint32_t half_h = in.gy / 2;
    auto [along_cols, pieces] = make_pieces(blk_rows, blk_cols, C);

    const OrientResult r_y = eval_orient(pieces, rect_w, half_h, Orientation::MOnY);
    const OrientResult r_x = eval_orient(pieces, rect_w, half_h, Orientation::MOnX);
    const auto key_y = std::pair{r_y.cost, r_y.nom_m * r_y.nom_n};
    const auto key_x = std::pair{r_x.cost, r_x.nom_m * r_x.nom_n};
    const bool pick_x = key_x < key_y;
    const Orientation orient = pick_x ? Orientation::MOnX : Orientation::MOnY;
    const OrientResult& best = pick_x ? r_x : r_y;

    Plan plan{
        .G = in.G,
        .Mt = in.Mt,
        .Kt = in.Kt,
        .Nt = in.Nt,
        .scatter_rows = in.scatter_rows,
        .ring = in.ring,
        .blk_rows = blk_rows,
        .blk_cols = blk_cols,
        .along_cols = along_cols,
        .C = C,
        .pieces = std::move(pieces),
        .orientation = orient,
        .lines_m = best.lm,
        .lines_n = best.ln,
        .nom_m = best.nom_m,
        .nom_n = best.nom_n,
        .P = best.nom_m * best.nom_n,
        .kb = 1,
        .a_mode = ResidencyMode::Stream,
        .w_mode = ResidencyMode::Stream,
        .a_slabs = 1,
        .w_slabs = 1,
        .gx = in.gx,
        .gy = in.gy,
        .rect_w = rect_w,
        .half_h = half_h,
        .a_tile_bytes = in.a_tile_bytes,
        .w_tile_bytes = in.w_tile_bytes,
        .footprint = 0,
        .budget = in.budget,
        .d_fin = kDefaultFinDepth,
        .full_sync = in.full_sync,
    };
    plan.spill_pages = compute_spill_pages(plan);
    const bool fits = choose_residency(plan);
    return PlanCandidate{.plan = std::move(plan), .fits = fits, .tiles_per_core = best.cost};
}

uint64_t dram_bytes(const Plan& plan) {
    uint64_t total = 0;
    const uint32_t NI = plan.G * plan.C;
    for (uint32_t h = 0; h < kHalves; ++h) {
        for (uint32_t i = 0; i < NI; ++i) {
            const Piece& pc = plan.pieces[h][i % plan.C];
            if (loads_operand(plan, true, i)) {
                total += static_cast<uint64_t>(pc.pr) * plan.Kt * plan.a_tile_bytes;
            }
            if (loads_operand(plan, false, i)) {
                total += static_cast<uint64_t>(pc.pc) * plan.Kt * plan.w_tile_bytes;
            }
        }
    }
    return total + static_cast<uint64_t>(plan.blk_rows) * plan.blk_cols * bf16_tile_bytes();
}

Plan compute_plan(const PlanInputs& in) {
    if (in.gy % 2 != 0) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: the worker grid height {} must be even (two halves)", in.gy));
    }
    const uint32_t blk_rows = in.scatter_rows ? in.Mt / in.G : in.Mt;
    const uint32_t blk_cols = in.scatter_rows ? in.Nt : in.Nt / in.G;
    const uint32_t long_dim = std::max(blk_rows, blk_cols);

    struct Scored {
        double score = 0.0;
        uint32_t C = 1;
        PlanCandidate cand;
    };
    std::vector<Scored> scored;
    for (uint32_t C : kChunkCandidates) {
        if (kHalves * C > long_dim) {
            continue;
        }
        PlanCandidate cand = plan_for_c(in, C);
        const double t_mm = static_cast<double>(in.G) * cand.tiles_per_core * in.Kt * in.fidelity_cycles / kClkHz;
        const double t_dram = static_cast<double>(dram_bytes(cand.plan)) / kDramBytesPerS;
        scored.push_back(Scored{.score = std::max(t_mm, t_dram), .C = C, .cand = std::move(cand)});
    }
    if (scored.empty()) {
        scored.push_back(Scored{.score = 0.0, .C = 1, .cand = plan_for_c(in, 1)});
    }
    double best_t = scored[0].score;
    for (const auto& s : scored) {
        best_t = std::min(best_t, s.score);
    }

    size_t chosen_idx = 0;
    bool have_full = false;
    uint32_t best_full_c = 0;
    std::pair<uint32_t, int32_t> best_small_key{0, -1000000};
    bool have_small = false;
    for (size_t i = 0; i < scored.size(); ++i) {
        if (scored[i].score > best_t * (1.0 + kChunkTie)) {
            continue;
        }
        if (scored[i].cand.plan.P >= kMinPieceTiles) {
            if (!have_full || scored[i].C > best_full_c) {
                have_full = true;
                best_full_c = scored[i].C;
                chosen_idx = i;
            }
        } else if (!have_full) {
            const std::pair<uint32_t, int32_t> key{scored[i].cand.plan.P, -static_cast<int32_t>(scored[i].C)};
            if (!have_small || key > best_small_key) {
                have_small = true;
                best_small_key = key;
                chosen_idx = i;
            }
        }
    }

    uint32_t C = scored[chosen_idx].C;
    Plan plan = std::move(scored[chosen_idx].cand.plan);
    bool fits = scored[chosen_idx].cand.fits;
    while (!fits && kHalves * (C + 1) <= long_dim) {
        ++C;
        auto next = plan_for_c(in, C);
        plan = std::move(next.plan);
        fits = next.fits;
    }
    if (!fits) {
        throw std::invalid_argument(fmt::format(
            "matmul_reduce_scatter: no chunk count fits L1 (footprint {} > budget {})", plan.footprint, plan.budget));
    }
    tune_plan(plan);
    if (std::max(plan.lines_m, plan.lines_n) > 16) {
        throw std::invalid_argument(
            "matmul_reduce_scatter: more than 16 lines per half (the line rotation is a 4-bit field)");
    }
    return plan;
}

auto plan_knobs(const Plan& p) {
    return std::make_tuple(p.C, p.orientation, p.a_mode, p.w_mode, p.kb, p.d_fin, p.end_kb, p.end_finish_hold);
}

std::vector<uint32_t> line_owner_order(uint32_t G, uint32_t p) {
    std::vector<uint32_t> others;
    others.reserve(G);
    for (uint32_t b = 0; b < G; ++b) {
        if (b != p) {
            others.push_back(b);
        }
    }
    auto arrival = [&](uint32_t b) -> uint32_t {
        if (b > p) {
            return p == 0 ? 0 : p + (G - 1 - b);
        }
        return p == G - 1 ? 0 : (G - 1 - p) + b;
    };
    auto out_load = [&](uint32_t b) -> uint32_t { return b > p ? (G - 1 - p) : p; };
    std::sort(others.begin(), others.end(), [&](uint32_t a, uint32_t b) {
        const int32_t da = -std::abs(static_cast<int32_t>(a) - static_cast<int32_t>(p));
        const int32_t db = -std::abs(static_cast<int32_t>(b) - static_cast<int32_t>(p));
        return std::make_tuple(arrival(a), out_load(a), da) < std::make_tuple(arrival(b), out_load(b), db);
    });
    others.push_back(p);
    return others;
}

}  // namespace

uint32_t Plan::a_round_tiles(uint32_t kb_val) const {
    const uint32_t window = nom_m * kb_val;
    return std::max(1u, std::min(window, kMaxRoundTiles));
}

uint32_t Plan::w_round_rows(uint32_t kb_val) const { return std::max(1u, std::min(kb_val, kMaxRoundTiles / nom_n)); }

uint32_t Plan::cap_pages(bool is_a, uint32_t kb_val) const {
    const ResidencyMode mode = is_a ? a_mode : w_mode;
    const uint32_t nom = is_a ? nom_m : nom_n;
    const uint32_t slabs = is_a ? a_slabs : w_slabs;
    if (mode == ResidencyMode::Stream) {
        return kStreamDepth * nom * kb_val;
    }
    if (mode == ResidencyMode::Step) {
        return nom * Kt;
    }
    return slabs * nom * Kt;
}

std::pair<uint32_t, uint32_t> landing_pages_per_dir(uint32_t G, uint32_t C, bool ring) {
    if (ring) {
        return {(G - 1) * C, (G - 1) * C};
    }
    uint32_t fwd = 0;
    uint32_t bwd = 0;
    for (uint32_t p = 0; p < G; ++p) {
        if (p > 0) {
            fwd = std::max(fwd, (G - p) * C);
        }
        if (p + 1 < G) {
            bwd = std::max(bwd, (p + 1) * C);
        }
    }
    return {fwd, bwd};
}

bool loads_operand(const Plan& plan, bool is_a, uint32_t item_idx) {
    const ResidencyMode mode = is_a ? plan.a_mode : plan.w_mode;
    const uint32_t slabs = is_a ? plan.a_slabs : plan.w_slabs;
    if (mode == ResidencyMode::Stream) {
        return true;
    }
    if (mode == ResidencyMode::Step) {
        return item_idx % plan.C == 0;
    }
    return item_idx < slabs;
}

std::pair<uint32_t, uint32_t> piece_rot(const Plan& plan, uint32_t owner, uint32_t ch) {
    const uint32_t k = owner * plan.C + ch;
    const uint32_t rm = plan.a_mode == ResidencyMode::Stream ? (k % plan.lines_m) : 0;
    const uint32_t rn = plan.w_mode == ResidencyMode::Stream ? (k % plan.lines_n) : 0;
    return {rm, rn};
}

std::array<std::vector<ChipItem>, kHalves> chip_items(uint32_t G, uint32_t p, uint32_t C, bool ring) {
    std::array<std::vector<ChipItem>, kHalves> halves;
    for (uint32_t h = 0; h < kHalves; ++h) {
        auto& items = halves[h];
        items.reserve(static_cast<size_t>(G) * C);
        if (ring) {
            const int32_t sign = h == 0 ? 1 : -1;
            const uint32_t arr = h == 0 ? mrs::item::ARR_FWD : mrs::item::ARR_BWD;
            const uint32_t out = h == 0 ? mrs::item::OUT_FWD : mrs::item::OUT_BWD;
            for (uint32_t t = 0; t < G; ++t) {
                const int32_t raw = static_cast<int32_t>(p) - sign * static_cast<int32_t>(1 + t);
                const uint32_t o = static_cast<uint32_t>(
                    ((raw % static_cast<int32_t>(G)) + static_cast<int32_t>(G)) % static_cast<int32_t>(G));
                const uint32_t f = (t > 0 ? arr : 0u) | (t + 1 < G ? out : mrs::item::FINAL);
                for (uint32_t ch = 0; ch < C; ++ch) {
                    items.push_back(ChipItem{.owner = o, .ch = ch, .flags = f});
                }
            }
        } else {
            for (uint32_t b : line_owner_order(G, p)) {
                uint32_t f = 0;
                if (b > p) {
                    f = (p > 0 ? mrs::item::ARR_FWD : 0u) | mrs::item::OUT_FWD;
                } else if (b < p) {
                    f = (p + 1 < G ? mrs::item::ARR_BWD : 0u) | mrs::item::OUT_BWD;
                } else {
                    f = mrs::item::FINAL | (p > 0 ? mrs::item::ARR_FWD : 0u) | (p + 1 < G ? mrs::item::ARR_BWD : 0u);
                }
                for (uint32_t ch = 0; ch < C; ++ch) {
                    items.push_back(ChipItem{.owner = b, .ch = ch, .flags = f});
                }
            }
        }
    }
    return halves;
}

bool a_halves_match(const Plan& plan, const std::array<std::vector<ChipItem>, kHalves>& items) {
    const uint32_t lm = plan.lines_m;
    const size_t n = items[0].size();
    for (size_t i = 0; i < n; ++i) {
        for (uint32_t m = 0; m < lm; ++m) {
            std::array<std::pair<uint32_t, uint32_t>, kHalves> row_desc{};
            for (uint32_t h = 0; h < kHalves; ++h) {
                const ChipItem& it = items[h][i];
                const Piece& pc = plan.pieces[h][it.ch];
                const auto [rm, _] = piece_rot(plan, it.owner, it.ch);
                const uint32_t per = tt::div_up(pc.pr, lm);
                const uint32_t base = (plan.scatter_rows ? it.owner * plan.blk_rows : 0u) + pc.r0;
                const uint32_t rot_idx = (m + rm) % lm;
                const uint32_t off = rot_idx * per;
                const uint32_t len = off >= pc.pr ? 0u : std::min(per, pc.pr - off);
                row_desc[h] = {len, base + off};
            }
            if (row_desc[0] != row_desc[1]) {
                return false;
            }
        }
    }
    return true;
}

std::shared_ptr<const Plan> solve_plan(const PlanInputs& in) {
    static ttsl::Indestructible<std::map<PlanInputs, std::shared_ptr<const Plan>>> memo;
    static std::mutex memo_mutex;
    const std::lock_guard<std::mutex> lock(memo_mutex);
    auto& map = memo.get();
    auto it = map.find(in);
    if (it != map.end()) {
        return it->second;
    }
    auto solved = std::make_shared<const Plan>(compute_plan(in));
    if (map.size() >= kMaxPlanMemoEntries) {
        map.clear();
    }
    return map.emplace(in, std::move(solved)).first->second;
}

PlanInputs canonicalize_plan_inputs(const PlanInputs& in) {
    thread_local bool tl_valid = false;
    thread_local PlanInputs tl_key{};
    thread_local PlanInputs tl_val{};
    if (tl_valid && tl_key == in) {
        return tl_val;
    }
    static ttsl::Indestructible<std::map<PlanInputs, PlanInputs>> canon_memo;
    static std::mutex canon_mutex;
    {
        const std::lock_guard<std::mutex> lock(canon_mutex);
        auto it = canon_memo.get().find(in);
        if (it != canon_memo.get().end()) {
            tl_key = in;
            tl_val = it->second;
            tl_valid = true;
            return it->second;
        }
    }
    const auto plan = solve_plan(in);
    PlanInputs at_footprint = in;
    at_footprint.budget = std::max(plan->footprint, plan->end_footprint);
    PlanInputs result = in;
    try {
        if (plan_knobs(*solve_plan(at_footprint)) == plan_knobs(*plan)) {
            result = at_footprint;
        }
    } catch (const std::invalid_argument&) {
        result = in;
    }
    const std::lock_guard<std::mutex> lock(canon_mutex);
    if (canon_memo.get().size() >= kMaxPlanMemoEntries) {
        canon_memo.get().clear();
    }
    canon_memo.get().emplace(in, result);
    tl_key = in;
    tl_val = result;
    tl_valid = true;
    return result;
}

}  // namespace ttnn::operations::matmul_reduce_scatter::detail
