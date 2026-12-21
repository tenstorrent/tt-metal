// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The AICLK model's data and lookups (clock.hpp: the model, the solvers, units): the default TDP contour (die
// qb2-120-p03t08), the contour in use and its per-die replacement (cache records, AMM_DIE_CONTOUR, the mesh minimum),
// censoring of points on the firmware floor, clock(G), and the power-per-busy-cycle table duty_k (DUTY_K / DUTY_K_IL).
// Nothing here prices time; the cost models turn their cycles and bytes into an activity G and read f here.
// DESIGN §1.8 (clock, TDP, throttle), §2.10 (clock model and per-die calibration), §2.28 ACT, §2.30 NTP.

#include "clock.hpp"

#include "../amm_debug.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <tuple>
#include <iomanip>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

namespace ttnn::experimental::prim::automatmul::clk {

// G = TFLOPS x 1e3 x cycles per pair / 65536 (65536 flops per 32x32x32 pair): the busy core-cycles per second (x 1e9)
// that delivered those TFLOPS; f = G / cores (every core busy in the probe).
Contour contour_from_probe(
    const std::map<Key, std::vector<std::pair<int, double>>>& tflops, const std::map<Key, double>& cyc) {
    Contour out;
    for (const auto& [k, pts] : tflops) {
        std::vector<Point> g;
        for (const auto& [n, t] : pts) {
            const double G = t * 1e3 * cyc.at(k) / 65536;
            g.emplace_back(G / n, G);
        }
        std::stable_sort(g.begin(), g.end(), [](const Point& a, const Point& b) { return a.second < b.second; });
        out[k] = g;
    }
    return out;
}

// The default contour. Measured: die qb2-120-p03t08 (TTOP), TFLOPS of tt-metal's L1-resident 2D matmul at 32 / 55 /
// 88 / 110 cores under the 125 W TDP (perf-data/raw/ttop_same/amm10/tdp_probe.jsonl), and its cycles per tile pair on
// 8 cores at 1.35 GHz (amm10/cyc_probe.jsonl, min over subblocks). Not censored (no point near F_MIN). Dies differ in
// contour shape, so a die's own contour replaces it where cached. DESIGN §1.8 "Dies differ", §2.10.
const Contour& tdp_p03t08() {
    static const Contour c = contour_from_probe(
        {
            {{"bf8", "LoFi"}, {{32, 109.88}, {55, 166.13}, {88, 221.74}, {110, 247.65}}},
            {{"bf8", "HiFi2"}, {{32, 66.3}, {55, 102.11}, {88, 137.72}, {110, 154.42}}},
            {{"bf8", "HiFi4"}, {{32, 37.84}, {55, 59.25}, {88, 79.56}, {110, 88.87}}},
            {{"bf16", "HiFi2"}, {{32, 65.42}, {55, 97.12}, {88, 128.69}, {110, 142.63}}},
            {{"bf16", "HiFi4"}, {{32, 37.6}, {55, 56.86}, {88, 75.86}, {110, 84.18}}},
            {{"bf4", "LoFi"}, {{32, 111.64}, {55, 174.0}, {88, 236.88}, {110, 265.35}}},
        },
        {{{"bf8", "LoFi"}, 25.35},
         {{"bf8", "HiFi2"}, 42.29},
         {{"bf8", "HiFi4"}, 74.29},
         {{"bf16", "LoFi"}, 30.63},
         {{"bf16", "HiFi2"}, 42.7},
         {{"bf16", "HiFi4"}, 74.79},
         {{"bf4", "LoFi"}, 24.9},
         {{"bf4", "HiFi2"}, 41.88}});
    return c;
}

// CAL (DESIGN §2.57): the clock model in use. A ModelScope sets this thread's model (the planning entries: their
// device's); outside any scope the process default model, which use_contour / reset_contour / apply / set_pin replace
// (offline tools and tests). Every model gets a new generation (curve_cached's key). The default's models are kept
// alive for the process (readers hold a raw pointer; they are replaced only by those calls, a handful per process).
namespace {
std::mutex g_mu;
std::atomic<uint64_t> g_gen{0};
std::atomic<uint64_t> g_cid{0};
thread_local const Model* t_model = nullptr;
std::atomic<const Model*> g_def{nullptr};
std::deque<ModelPtr>& def_store() {
    static std::deque<ModelPtr> s;
    return s;
}
// the contour's content hash (FNV-1a over every key and point's bits): the same contour has the same id in every
// process, so plan-cache keys (and USE2's exported plans) carry it
uint64_t contour_hash(const Contour& c) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ULL;
        }
    };
    for (const auto& [k, pts] : c) {
        for (char ch : k.first + "|" + k.second) {
            mix(uint64_t(uint8_t(ch)));
        }
        for (const auto& [f, g] : pts) {
            uint64_t bf = 0, bg = 0;
            std::memcpy(&bf, &f, sizeof f);
            std::memcpy(&bg, &g, sizeof g);
            mix(bf);
            mix(bg);
        }
    }
    return h;
}
ModelPtr build(Contour c, std::optional<Pin> p, uint64_t /*cid: the content hash below*/) {
    auto m = std::make_shared<Model>();
    m->contour = std::move(c);
    m->pin = p;
    m->cid = contour_hash(m->contour);
    m->gen = g_gen.fetch_add(1) + 1;
    return m;
}
// g_mu held
void install_default(ModelPtr m) {
    def_store().push_back(m);
    g_def.store(m.get(), std::memory_order_release);
}
const Model* def_model() {
    static const bool once = [] {
        std::lock_guard<std::mutex> lock(g_mu);
        install_default(build(tdp_p03t08(), std::nullopt, 0));
        return true;
    }();
    (void)once;
    return g_def.load(std::memory_order_acquire);
}
}  // namespace

uint64_t new_contour_id() { return g_cid.fetch_add(1) + 1; }

ModelPtr make_model(const std::optional<Contour>& own, std::optional<Pin> pin, uint64_t cid) {
    Contour c = tdp_p03t08();
    if (own) {
        for (const auto& [k, v] : *own) {
            c[k] = v;
        }
    }
    return build(std::move(c), pin, cid);
}

const Model& model() { return t_model ? *t_model : *def_model(); }

ModelPtr model_ptr() {
    if (t_model) {
        return ModelPtr(ModelPtr{}, t_model);  // non-owning: the scope that set it outlives this thread's use
    }
    const Model* d = def_model();
    std::lock_guard<std::mutex> lock(g_mu);
    for (const auto& m : def_store()) {
        if (m.get() == d) {
            return m;
        }
    }
    return ModelPtr(ModelPtr{}, d);
}

ModelScope::ModelScope(ModelPtr m) : m_(std::move(m)) {
    if (m_) {
        prev_ = t_model;
        t_model = m_.get();
        set_ = true;
    }
}

ModelScope::~ModelScope() {
    if (set_) {
        t_model = prev_;
    }
}

const Contour& tdp() { return model().contour; }

// CLK (DESIGN §2.47): the pinned clock of the model in use (CAL: per model; set_pin sets the default model's)
void set_pin(std::optional<Pin> p) {
    const Model* d = def_model();
    std::lock_guard<std::mutex> lock(g_mu);
    install_default(build(d->contour, p, d->cid));
}

std::optional<Pin> pin() { return model().pin; }

std::optional<double> flat_pin() {
    const auto& p = model().pin;
    if (!p || p->f <= 0.0 || !p->all) {
        return std::nullopt;
    }
    return p->f;
}

double price_clock() {
    const auto& p = model().pin;
    return p && p->f > 0.0 ? p->f : F_MAX;
}

void use_contour(const Contour& c) {
    const Model* d = def_model();
    std::lock_guard<std::mutex> lock(g_mu);
    Contour n = d->contour;
    for (const auto& [k, v] : c) {
        n[k] = v;
    }
    install_default(build(std::move(n), d->pin, new_contour_id()));
}

void reset_contour() {
    const Model* d = def_model();
    std::lock_guard<std::mutex> lock(g_mu);
    install_default(build(tdp_p03t08(), d->pin, 0));
}

// CLK: a point within F_CENSOR of F_MIN sits on the firmware clamp (power >= TDP there), so the contour reaches F_MIN
// at or before that activity: it becomes (F_MIN, G x F_MIN / f), the probe's activity at the clamp clock (an upper
// bound on the contour's clock there, exact beyond it since clock() never goes below F_MIN); later points are dropped.
// DESIGN §2.10 "(CLK) Floor and censored points".
std::vector<Point> censor(std::vector<Point> pts) {
    const double lim = F_MIN * (1 + F_CENSOR);
    std::stable_sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) { return a.second < b.second; });
    std::vector<Point> out;
    for (const auto& [f, g] : pts) {
        if (f <= lim) {
            out.emplace_back(F_MIN, g * F_MIN / f);
            break;
        }
        out.emplace_back(f, g);
    }
    return out;
}

namespace {
const std::vector<Point>& contour_pts(const std::string& dtype, const std::string& fid, bool dst16) {
    const auto& T = tdp();
    auto it = T.end();
    if (dst16) {  // ISR-7 (_cost2d.clock): the bf16-Dst contour first
        it = T.find({dtype, fid + "|d16"});
        if (it == T.end() || it->second.empty()) {
            it = T.find({"bf8", fid + "|d16"});
        }
    }
    if (it == T.end() || it->second.empty()) {
        it = T.find({dtype, fid});
    }
    if (it == T.end() || it->second.empty()) {
        it = T.find({"bf8", fid});
    }
    if (it == T.end() || it->second.empty()) {
        it = T.find({"bf8", "HiFi2"});
    }
    return it->second;
}
}  // namespace

namespace {
double contour_clock(const std::string& dtype, const std::string& fid, double gcyc, bool dst16);
}  // namespace

// CLK: a pinned clock replaces the contour (every die pinned) or caps it (the slowest die: some die not pinned)
double clock(const std::string& dtype, const std::string& fid, double gcyc, bool dst16) {
    const auto& pn = model().pin;
    const double pf = pn ? pn->f : 0.0;
    if (pf > 0.0 && pn->all) {
        return pf;
    }
    const double f = contour_clock(dtype, fid, gcyc, dst16);
    return pf > 0.0 ? std::min(pf, f) : f;
}

namespace {
double contour_clock(const std::string& dtype, const std::string& fid, double gcyc, bool dst16) {
    const auto& pts = contour_pts(dtype, fid, dst16);
    const double f0 = pts[0].first, g0 = pts[0].second;
    // Below the lowest probe point (32 cores): F_MAX up to half its activity, then linear to the point. PROVENANCE
    // UNKNOWN: no measurement below 32 cores; the g0 / 2 knee is the Python reference's choice (_cost2d.clock).
    if (gcyc <= g0) {
        return gcyc <= g0 / 2 ? F_MAX : F_MAX + (f0 - F_MAX) * (gcyc - g0 / 2) / (g0 / 2);
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto [a0, b0] = pts[i];
        const auto [a1, b1] = pts[i + 1];
        if (gcyc <= b1) {
            return std::max(F_MIN, a0 + (a1 - a0) * (gcyc - b0) / (b1 - b0));
        }
    }
    // Beyond the last point (110 cores, or the censored floor point): the last segment extended, never below F_MIN.
    // PROVENANCE UNKNOWN: marked [A] (assumed) in the Python reference; past a censored point it is exact (F_MIN).
    const auto [a0, b0] = pts[pts.size() - 2];
    const auto [a1, b1] = pts[pts.size() - 1];
    return std::max(F_MIN, a1 + (a1 - a0) * (gcyc - b1) / (b1 - b0));
}
}  // namespace

uint64_t contour_generation() { return model().gen; }  // CAL: the model in use (unique per model)

const Curve& curve_cached(const std::string& dtype, const std::string& fid, bool dst16) {
    struct E {
        std::string dt, fid;
        bool d16;
        uint64_t gen;
        Curve c;
    };
    thread_local std::deque<E> memo;
    const uint64_t gen = contour_generation();
    for (const auto& e : memo) {
        if (e.gen == gen && e.d16 == dst16 && e.dt == dtype && e.fid == fid) {
            return e.c;
        }
    }
    if (memo.size() > 32) {
        memo.clear();
    }
    memo.push_back(E{dtype, fid, dst16, gen, curve(dtype, fid, dst16)});
    return memo.back().c;
}

namespace {
// CLK: the contour's curve capped at the pinned clock pf (some die not pinned): each piece's line min(pf, a + b G)
// split where it crosses pf (a piece floored at F_MIN stays floored: pf >= F_MIN). Capping a non-increasing curve at a
// constant keeps it non-increasing, so the curve stays monotone where it was.
Curve cap_curve(const Curve& c, double pf) {
    Curve out;
    out.monotone = c.monotone;
    for (const auto& p : c.pieces) {
        auto above = [&](double G) { return p.a + p.b * G > pf; };
        if (p.b == 0.0) {
            out.pieces.push_back(p.a > pf ? Curve::Piece{p.g0, p.g1, pf, 0.0, false} : p);
            continue;
        }
        const double gx = (pf - p.a) / p.b;  // where the line meets pf
        if (gx <= p.g0 || gx >= p.g1) {      // no crossing inside the piece: all above or all below
            const double gm = std::isfinite(p.g0) ? (std::isfinite(p.g1) ? 0.5 * (p.g0 + p.g1) : p.g0 + 1.0)
                                                  : (std::isfinite(p.g1) ? p.g1 - 1.0 : 0.0);
            out.pieces.push_back(above(gm) ? Curve::Piece{p.g0, p.g1, pf, 0.0, false} : p);
            continue;
        }
        const bool first_above = p.b < 0.0;  // a falling line is above pf before gx
        Curve::Piece lo_part = p, hi_part = p;
        lo_part.g1 = gx;
        hi_part.g0 = gx;
        if (first_above) {
            lo_part = Curve::Piece{p.g0, gx, pf, 0.0, false};
        } else {
            hi_part = Curve::Piece{gx, p.g1, pf, 0.0, false};
        }
        out.pieces.push_back(lo_part);
        out.pieces.push_back(hi_part);
    }
    return out;
}
}  // namespace

Curve curve(const std::string& dtype, const std::string& fid, bool dst16) {
    if (const auto p = pin()) {
        if (p->all) {  // CLK: one flat piece (fixed_clock returns it at once)
            Curve c;
            c.monotone = true;
            c.pieces.push_back({-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), p->f,
                                0.0, false});
            return c;
        }
    }
    Curve c;
    const auto& pts = contour_pts(dtype, fid, dst16);
    c.monotone = clock_monotone(dtype, fid, dst16);
    if (pts.size() < 2) {
        return c;
    }
    const double f0 = pts[0].first, g0 = pts[0].second;
    c.pieces.push_back({-std::numeric_limits<double>::infinity(), g0 / 2, F_MAX, 0.0, false});
    // F_MAX + (f0 - F_MAX) (G - g0 / 2) / (g0 / 2)
    const double b0 = (f0 - F_MAX) / (g0 / 2);
    c.pieces.push_back({g0 / 2, g0, F_MAX - b0 * (g0 / 2), b0, false});
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto [a0, q0] = pts[i];
        const auto [a1, q1] = pts[i + 1];
        const double b = (a1 - a0) / (q1 - q0);
        c.pieces.push_back({q0, q1, a0 - b * q0, b, true});
    }
    const auto [a0, q0] = pts[pts.size() - 2];
    const auto [a1, q1] = pts[pts.size() - 1];
    const double b = (a1 - a0) / (q1 - q0);
    c.pieces.push_back({q1, std::numeric_limits<double>::infinity(), a1 - b * q1, b, true});
    if (const auto p = pin()) {  // CLK: some die not pinned: the contour capped at the pin
        return cap_curve(c, p->f);
    }
    return c;
}

namespace {
const std::vector<Point>& duty_tab(const std::string& dtype, const std::string& fid, bool il);
const std::vector<Point>& contour_pts(const std::string& dtype, const std::string& fid, bool dst16);
}  // namespace

std::vector<double> duty_k_knots(const std::string& dtype, const std::string& fid, bool il) {
    const auto& pts = duty_tab(dtype, fid, il);
    std::vector<double> out;
    for (size_t i = 0; i < pts.size(); ++i) {
        out.push_back(pts[i].first);
        if (i + 1 < pts.size()) {
            const auto [a0, k0] = pts[i];
            const auto [a1, k1] = pts[i + 1];
            if (k1 != k0) {
                out.push_back(a0 + (0.5 - k0) * (a1 - a0) / (k1 - k0));
            }
        }
    }
    return out;
}

bool clock_monotone(const std::string& dtype, const std::string& fid, bool dst16) {
    const auto& pts = contour_pts(dtype, fid, dst16);
    if (pts.size() < 2 || pts[0].first > F_MAX) {
        return false;
    }
    for (size_t i = 0; i < pts.size(); ++i) {
        if (pts[i].first < F_MIN || (i + 1 < pts.size() && (pts[i + 1].first > pts[i].first ||
                                                              pts[i + 1].second <= pts[i].second))) {
            return false;
        }
    }
    return true;
}

namespace {
const std::vector<Point>& duty_tab(const std::string& dtype, const std::string& fid, bool il) {
    // DUTY_K: (FPU duty d, power per busy cycle k) points, k = 1 at the contour kernel's 1x4 duty. Measured: MEAS_cp
    // s9 (subblock widths 1x1-1x4, 110 vs 88 cores) and s12 (AMM_FASTBLK at pcm 4 pcn 12, 110 cores; its bf8 LoFi
    // 0.800 GHz point was on the clamp, and the uncensored CLK re-measurement gives the same 1.135). Two points are
    // weaker: bf8 HiFi2 (0.96, 1.04) (PROVENANCE UNKNOWN: DESIGN §2.10 CLK says "never measured"; CLK measured
    // k(0.945) 1.067) and bf16 HiFi4 (0.973, 1.0) (s12 on p02t05 read on p03t06's contour; CLK measured k(0.972)
    // 1.018). CLK's re-measured points above d 0.89 are NOT landed: they moved 26 near-tie picks 1.3 % slower
    // (DESIGN §2.10 CLK, §4 CLK-5).
    // DESIGN §1.8 "Power per busy cycle rises with FPU duty", §2.10 CLK.
    static const std::map<Key, std::vector<Point>> tab2{
        {{"bf8", "LoFi"}, {{0.515, 0.73}, {0.742, 0.95}, {0.806, 1.0}, {0.895, 1.134}}},
        {{"bf4", "LoFi"}, {{0.602, 0.86}, {0.760, 0.97}, {0.807, 1.0}, {0.897, 1.108}}},
        {{"bf8", "HiFi2"}, {{0.802, 0.947}, {0.865, 0.975}, {0.892, 1.0}, {0.96, 1.04}}},
        {{"bf16", "HiFi4"}, {{0.894, 0.944}, {0.930, 0.965}, {0.944, 1.0}, {0.973, 1.0}}}};
    // NTP: _cost2d.DUTY_K_IL (ACT's measured points below the 2D range, DESIGN.md 2.28 / 2.30)
    // Measured: HRV job J 263352 (bf8 HiFi2) and DRM job 263485 (bf8 LoFi, bf8 HiFi2, bf16 HiFi4), act_probe /
    // act2_probe on p01t06 dies 0 / 1 against their own contours; the rest is DUTY_K. Used for the 1D in-place
    // interleaved read only (the other 1D plans keep their old activity form: ACT, measured, not landed).
    static const std::map<Key, std::vector<Point>> tab_il{
        {{"bf8", "LoFi"}, {{0.441, 0.573}, {0.475, 0.714}, {0.515, 0.73}, {0.742, 0.95}, {0.806, 1.0}, {0.895, 1.134}}},
        {{"bf4", "LoFi"}, {{0.602, 0.86}, {0.760, 0.97}, {0.807, 1.0}, {0.897, 1.108}}},
        {{"bf8", "HiFi2"},
         {{0.494, 0.585}, {0.570, 0.657}, {0.618, 0.69}, {0.755, 0.94}, {0.802, 0.947}, {0.865, 0.975}, {0.892, 1.0},
          {0.96, 1.04}}},
        {{"bf16", "HiFi4"}, {{0.768, 0.79}, {0.862, 0.945}, {0.894, 0.944}, {0.930, 0.965}, {0.944, 1.0}, {0.973, 1.0}}}};
    // P7: the last (dtype, fid, il) per thread (a string-keyed map lookup per duty_k call before)
    thread_local std::string last_dt, last_fid;
    thread_local int last_il = -1;
    thread_local const std::vector<Point>* last = nullptr;
    if (last && last_il == int(il) && last_dt == dtype && last_fid == fid) {
        return *last;
    }
    const auto& tab = il ? tab_il : tab2;
    // a precision without a table reads its fidelity's (HiFi3 takes HiFi4's): PROVENANCE UNKNOWN (the Python
    // reference's DUTY_K_FID mapping, no measurement of HiFi3 or of bf16 / bf4 at the other fidelities)
    static const std::map<std::string, Key> by_fid{
        {"LoFi", {"bf8", "LoFi"}}, {"HiFi2", {"bf8", "HiFi2"}}, {"HiFi3", {"bf16", "HiFi4"}}, {"HiFi4", {"bf16", "HiFi4"}}};
    auto it = tab.find({dtype, fid});
    if (it == tab.end()) {
        auto f = by_fid.find(fid);
        it = tab.find(f != by_fid.end() ? f->second : Key{"bf8", "HiFi2"});
    }
    last_dt = dtype;
    last_fid = fid;
    last_il = int(il);
    last = &it->second;
    return it->second;
}
}  // namespace

double duty_k(const std::string& dtype, const std::string& fid, double d, bool il) {
    const auto& pts = duty_tab(dtype, fid, il);
    Point a, b;
    if (d <= pts[0].first) {
        a = pts[0];
        b = pts[1];
    } else if (d >= pts.back().first) {
        a = pts[pts.size() - 2];
        b = pts.back();
    } else {
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            if (d <= pts[i + 1].first) {
                a = pts[i];
                b = pts[i + 1];
                break;
            }
        }
    }
    // linear in d inside the table, the end segments extended outside it; floored at k = 0.5: PROVENANCE UNKNOWN (the
    // Python reference's floor; DUTY_K_IL's measured points down to d 0.44 stay above it, k >= 0.573)
    return std::max(0.5, a.second + (b.second - a.second) * (d - a.first) / (b.first - a.first));
}

// TINY4 (DESIGN.md 2.78 (b)): the th-row matmul's power per busy cycle. Measured (class M): calibrate role
// "mm:<th>:<sh>x<sw>" (the contour probe's program on th-row activation tiles, pcm 4 pcn 8 ibw 8 nb 8, the same pairs
// per pass) against the stock probe's contour on the same die and session (role at n cores and AICLK f: k = G(f) / (n f),
// G the stock contour; d = 8 x phases / cycles per pair): Galaxy 294411 (bh-glx-110-a09u20 chips 0 / 17, 75 W, 55 / 77
// cores, scratchpad/tiny2/data/j294411, t4/kd.py). An 8-row pair draws about half the contour kernel's power per busy
// cycle at any of its duties (k 0.49-0.54 at d 0.58-0.65; the 32-row table extrapolated read 0.61-0.69), a 16-row pair
// three quarters (0.76-0.78); the tall subblock (the weight tile kept in SrcA down the column) draws ~8 % below the wide
// one at the same duty. The 32-row control (mm:32:1x1 / 4x1, d 0.90 / 0.91) reads 0.957 / 0.969 (DUTY_K_IL 0.95-0.96).
int sub_class(int64_t sh, int64_t sw) { return sh * sw <= 1 ? 0 : (sw >= sh ? 1 : 2); }
namespace {
struct TinyK {
    std::array<std::vector<Point>, 3> cls;  // by sub_class: (d, k), d increasing
    std::vector<Point> all;                 // every class's points merged (d increasing; equal d: their mean k)
};
const TinyK* tiny_tab(const std::string& dtype, const std::string& fid, uint32_t th) {
    static const std::map<std::tuple<std::string, std::string, uint32_t>, TinyK> tab = [] {
        std::map<std::tuple<std::string, std::string, uint32_t>, std::array<std::vector<Point>, 3>> raw{
            // TINY5: QB2 294927 (qb2-120-p03t06 dies 0 / 2, 88 / 110 cores) merged: a class's k is the mean of the two
            // platforms' means where both measured it (they agree within 1-5 %: QB2 0.559 / 0.550 / 0.559 / 0.500 vs
            // Galaxy 0.530 / 0.539 / 0.541 / 0.490 at 8 rows bf16), the one platform's mean where only one did (QB2's
            // censored 8-row bf8 1x1 points dropped; Galaxy had no 16-row 1x4 bf16, 16-row bf8 1x1 / 4x1, 16-row bf4)
            {{"bf16", "HiFi4", 8}, {{{{0.582, 0.545}}, {{0.640, 0.550}, {0.646, 0.545}}, {{0.646, 0.495}}}}},
            {{"bf16", "HiFi4", 16}, {{{{0.570, 0.773}}, {{0.619, 0.848}}, {{0.619, 0.791}}}}},
            {{"bf8", "HiFi2", 8}, {{{{0.436, 0.428}}, {{0.627, 0.558}}, {{0.627, 0.522}}}}},
            {{"bf8", "HiFi2", 16}, {{{{0.435, 0.659}}, {{0.577, 0.818}}, {{0.577, 0.815}}}}},
            {{"bf4", "LoFi", 8}, {{{}, {{0.399, 0.416}}, {}}}},
            {{"bf4", "LoFi", 16}, {{{}, {{0.395, 0.635}}, {{0.331, 0.555}}}}}};
        std::map<std::tuple<std::string, std::string, uint32_t>, TinyK> out;
        for (auto& [k, c] : raw) {
            TinyK t;
            t.cls = c;
            std::map<double, std::pair<double, int>> m;
            for (const auto& v : c) {
                for (const auto& [d, kk] : v) {
                    m[d].first += kk;
                    m[d].second += 1;
                }
            }
            for (const auto& [d, s] : m) {
                t.all.emplace_back(d, s.first / s.second);
            }
            out.emplace(k, std::move(t));
        }
        return out;
    }();
    static const std::map<std::string, std::pair<std::string, std::string>> by_fid{
        {"LoFi", {"bf4", "LoFi"}}, {"HiFi2", {"bf8", "HiFi2"}}, {"HiFi3", {"bf16", "HiFi4"}}, {"HiFi4", {"bf16", "HiFi4"}}};
    const uint32_t t = th <= 8 ? 8 : 16;
    auto it = tab.find({dtype, fid, t});
    if (it == tab.end()) {
        const auto f = by_fid.find(fid);
        if (f != by_fid.end()) {
            it = tab.find({f->second.first, f->second.second, t});
        }
    }
    return it == tab.end() ? nullptr : &it->second;
}
double interp_hold(const std::vector<Point>& pts, double d) {
    if (d <= pts.front().first) {
        return pts.front().second;
    }
    if (d >= pts.back().first) {
        return pts.back().second;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        if (d <= pts[i + 1].first) {
            const auto [a, ka] = pts[i];
            const auto [b, kb] = pts[i + 1];
            return ka + (kb - ka) * (d - a) / (b - a);
        }
    }
    return pts.back().second;
}
bool tiny_k_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("TINY_K", "") != "0";
        gen = g;
    }
    return on;
}
}  // namespace

double duty_k_th(const std::string& dtype, const std::string& fid, double d, uint32_t th, int sub, bool il) {
    const TinyK* t = th < 32 && tiny_k_enabled() ? tiny_tab(dtype, fid, th) : nullptr;
    if (!t) {
        return duty_k(dtype, fid, d, il);
    }
    const auto& c = t->cls[size_t(std::clamp(sub, 0, 2))];
    return interp_hold(c.empty() ? t->all : c, d);
}

namespace {
// TINY11 (DESIGN.md 2.97): BANDS-loop points (d, k) by (dtype, fid, th) (filled from the power job; see the DESIGN)
const std::vector<Point>* bands_tab(const std::string& dtype, const std::string& fid, uint32_t th) {
    // TINY11 power job (Galaxy 297924, bh-glx-110-a09u02 chip 0, 75 W, fw 19.17.1): 201 forced BANDS configurations on
    // 8 / 16-row tiles x 2 passes, each a traced back-to-back loop (1 s warm, 3 s timed) with the clock the TDP limiter
    // settles at read from sysfs tt_aiclk (every 50 ms; telemetry only). k = (G_die(f) T 1e3 - the other activity) /
    // the tiny compute's cycles, G_die the die's own contour (the stock probe in the same job, start and end:
    // clock.cpp contour_from_mb1a's G = n f duty_k): TINY4's protocol on the BANDS loop itself. Points: TDP-limited
    // (f < 1.25 GHz) and priced right in cycles at that clock (|price at f / measured - 1| <= 0.04), binned by d
    // (scratchpad tiny11/pw/mk_ktab.py). The 2D probe's duty_k_th stated the BANDS loop 6-20 % high (8-row bf16
    // 0.546 against 0.43-0.58 by d).
    static const std::map<std::tuple<std::string, std::string, uint32_t>, std::vector<Point>> tab{
            {{"bf16", "HiFi4", 8}, {{0.593, 0.425}, {0.619, 0.465}, {0.648, 0.491}, {0.673, 0.528}, {0.687, 0.575}}},
            {{"bf16", "HiFi4", 16}, {{0.475, 0.589}, {0.563, 0.663}, {0.601, 0.701}}},
            {{"bf4", "LoFi", 8}, {{0.388, 0.397}, {0.423, 0.379}}},
            {{"bf4", "LoFi", 16}, {{0.371, 0.545}, {0.400, 0.556}}},
            {{"bf8", "HiFi2", 8}, {{0.468, 0.382}, {0.648, 0.500}}},
            {{"bf8", "HiFi2", 16}, {{0.398, 0.564}, {0.500, 0.630}, {0.563, 0.757}, {0.582, 0.835}}},
    };
    const auto it = tab.find({dtype, fid, th <= 8 ? 8u : 16u});
    return it == tab.end() || it->second.empty() ? nullptr : &it->second;
}
bool tiny_kb_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("TINY_KB", "") != "0";
        gen = g;
    }
    return on;
}
}  // namespace

double duty_k_bands(const std::string& dtype, const std::string& fid, double d, uint32_t th, int sub) {
    const std::vector<Point>* t = th < 32 && tiny_kb_enabled() && tiny_k_enabled() ? bands_tab(dtype, fid, th) : nullptr;
    if (!t) {
        return duty_k_th(dtype, fid, d, th, sub);
    }
    return interp_hold(*t, d);
}

double duty_k_th_min(const std::string& dtype, const std::string& fid, double d, uint32_t th, bool il) {
    const TinyK* t = th < 32 && tiny_k_enabled() ? tiny_tab(dtype, fid, th) : nullptr;
    if (!t) {
        return duty_k(dtype, fid, d, il);
    }
    double k = interp_hold(t->all, d);
    for (const auto& c : t->cls) {
        if (!c.empty()) {
            k = std::min(k, interp_hold(c, d));
        }
    }
    return k;
}

std::vector<double> duty_k_knots_th(const std::string& dtype, const std::string& fid, uint32_t th, bool il) {
    const TinyK* t = th < 32 && tiny_k_enabled() ? tiny_tab(dtype, fid, th) : nullptr;
    if (!t) {
        return duty_k_knots(dtype, fid, il);
    }
    std::vector<double> out;
    for (const auto& [d, k] : t->all) {
        out.push_back(d);
    }
    for (const auto& c : t->cls) {
        for (const auto& [d, k] : c) {
            out.push_back(d);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

bool cal2_roles() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        gen = g;
        on = debug::get_or("CAL2", "0") == "1";
    }
    return on;
}
double k_dram_b() { return cal2_roles() ? K_DRAM_B : K_DRAM_B_CPS3; }
double k_noc_b() { return cal2_roles() ? K_NOC_B : K_NOC_B_CPS3; }
double k_wreq() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local double k = K_WREQ;
    if (const uint64_t g = debug::generation(); g != gen) {
        gen = g;
        k = debug::get_or("WREQ", "") == "0" ? 0.0 : K_WREQ;
    }
    return k;
}

// CAL2 (DESIGN §2.72): in0_k by the activation's format: the role probe "in0:<fmt>" (CAL-1's fp32probe / calibrate
// role) against its bf16 twin, r = 1 + E / G_fpu on the session's own contour, each over its twin's r (the twin program
// reads 1.000-1.015 against calibrate.cpp's): QB2 291532 dies 0 / 2 (55 / 88 cores): bf4 0.811 0.812, bf8 0.933 0.931,
// fp32 1.056-1.077 (6 points); Galaxy 291533 chip 0 (55 cores): bf4 0.782 0.799, bf8 0.914 0.916, fp32 1.008-1.058
// (3 points). Means of the 4 / 4 / 9 points: 0.80, 0.924, 1.055; no dependence on the weight's fidelity (LoFi / HiFi2)
// or the platform beyond the spread.
double in0_k(double act_bpd) {
    if (!cal2_roles()) {
        return 1.0;
    }
    if (act_bpd >= 3.0) {
        return 1.055;  // fp32
    }
    if (act_bpd >= 1.5) {
        return 1.0;  // bf16: the contour kernel's
    }
    if (act_bpd >= 0.8) {
        return 0.924;  // bf8
    }
    return 0.80;  // bf4
}

namespace {
int phases(const std::string& fid) {
    return fid == "LoFi" ? 1 : (fid == "HiFi2" ? 2 : (fid == "HiFi3" ? 3 : 4));
}
}  // namespace

// W8: a die's contour from automatmul's own L1-resident compute probe (cores, f, cycles per pair): G = cores x f x
// duty_k(the probe's FPU duty 16 x phases / cycles), i.e. in the busy-cycle units clock() reads, then censored.
// DESIGN §2.10 "Contour measurement", "Re-application" (cached raw points are reconverted, so a DUTY_K change applies).
Contour contour_from_mb1a(const std::map<Key, std::vector<std::array<double, 3>>>& points) {
    Contour out;
    for (const auto& [k, pts] : points) {
        std::vector<Point> g;
        for (const auto& [n, f, cyc] : pts) {
            const std::string fb = k.second.substr(0, k.second.find('|'));  // ISR-7: "fid|d16" -> its fidelity
            g.emplace_back(f, n * f * duty_k(k.first, fb, 16 * phases(fb) / cyc));
        }
        out[k] = censor(g);
    }
    return out;
}

Contour contour_from_record_json(const std::string& text) {
    const auto rec = nlohmann::json::parse(text);
    Contour out;
    if (!rec.is_object()) {
        return out;
    }
    auto split = [](const std::string& k) {
        const auto p = k.find('|');
        return Key{k.substr(0, p), k.substr(p + 1)};
    };
    if (rec.contains("points")) {
        std::map<Key, std::vector<std::array<double, 3>>> pts;
        for (const auto& [k, v] : rec["points"].items()) {
            if (v.empty()) {
                continue;
            }
            auto& dst = pts[split(k)];
            for (const auto& p : v) {
                dst.push_back({p[0].get<double>(), p[1].get<double>(), p[2].get<double>()});
            }
        }
        return contour_from_mb1a(pts);
    }
    const auto& src = rec.contains("contour") ? rec["contour"] : rec;
    for (const auto& [k, v] : src.items()) {
        if (k.find('|') == std::string::npos || !v.is_array() || v.empty()) {
            continue;
        }
        std::vector<Point> pts;
        bool ok = true;
        for (const auto& p : v) {
            if (!p.is_array() || p.size() != 2) {
                ok = false;
                break;
            }
            pts.emplace_back(p[0].get<double>(), p[1].get<double>());
        }
        std::stable_sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) { return a.second < b.second; });
        for (const auto& [f, g] : pts) {
            ok = ok && 0.2 < f && f < 3.0 && g > 0;  // a sanity range for a file's points, not a hardware limit
        }
        if (ok) {
            out[split(k)] = censor(pts);
        }
    }
    return out;
}

std::optional<Contour> read_cache(const std::string& path, const std::optional<std::string>& fw,
                                  std::optional<double> tdp) {
    std::ifstream f(path);
    if (!f) {
        return std::nullopt;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        const auto rec = nlohmann::json::parse(ss.str());
        if (!rec.is_object()) {
            return std::nullopt;
        }
        if (rec.contains("format") && rec["format"] != 1) {
            return std::nullopt;
        }
        if (fw.has_value() && !fw->empty() && rec.contains("fw") && rec["fw"].is_string() &&
            !rec["fw"].get<std::string>().empty() && rec["fw"].get<std::string>() != *fw) {
            return std::nullopt;
        }
        if (tdp.has_value() && *tdp != 0.0 && rec.contains("tdp_w") && rec["tdp_w"].is_number() &&
            rec["tdp_w"].get<double>() != 0.0 && std::abs(rec["tdp_w"].get<double>() - *tdp) > 0.5) {
            return std::nullopt;
        }
        auto c = contour_from_record_json(ss.str());
        if (c.empty()) {
            return std::nullopt;
        }
        return c;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::string cache_dir() {
    if (const char* d = std::getenv("AMM_CACHE_DIR"); d && *d) {
        return d;
    }
    const char* h = std::getenv("HOME");
    return std::string(h ? h : "") + "/.cache/automatmul";
}

std::string cache_path(const std::string& key) {
    std::string k = std::regex_replace(key, std::regex("[^0-9A-Za-z_.+-]"), "_");
    if (k.size() > 160) {
        // CALFIX: a mesh of many dies (a Galaxy's 32 chip ids: 543 characters) exceeds a file name's 255 bytes
        // (ENAMETOOLONG: std::filesystem::exists threw from new_device on every 8 x 4 mesh): the dies' count and a 64-bit
        // FNV-1a hash of the key name the file
        uint64_t h = 1469598103934665603ULL;
        for (unsigned char c : key) {
            h = (h ^ c) * 1099511628211ULL;
        }
        std::ostringstream o;
        o << "mesh" << (std::count(key.begin(), key.end(), '+') + 1) << "_" << std::hex << std::setw(16)
          << std::setfill('0') << h;
        k = o.str();
    }
    return cache_dir() + "/contour_" + k + ".json";
}

std::string key_of(const std::vector<uint64_t>& chip_ids) {
    std::string out;
    for (size_t i = 0; i < chip_ids.size(); ++i) {
        std::ostringstream o;
        o << std::hex << std::setw(16) << std::setfill('0') << chip_ids[i];
        out += (i ? "+" : "") + o.str();
    }
    return out;
}

std::optional<Contour> resolve(const std::optional<std::string>& key, const std::optional<std::string>& fw,
                               std::optional<double> tdp) {
    if (const char* ov = std::getenv("AMM_DIE_CONTOUR"); ov && *ov) {
        auto c = read_cache(ov);
        if (!c) {
            throw std::runtime_error(std::string("automatmul: AMM_DIE_CONTOUR=") + ov + " is not a readable contour file");
        }
        return c;
    }
    if (!key.has_value()) {
        return std::nullopt;
    }
    return read_cache(cache_path(*key), fw, tdp);
}

namespace {
double interp(std::vector<Point> pts, double g) {
    std::stable_sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) { return a.second < b.second; });
    if (pts.size() == 1) {
        return pts[0].first;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto [f0, g0] = pts[i];
        const auto [f1, g1] = pts[i + 1];
        if (g <= g1) {
            return f0 + (f1 - f0) * (g - g0) / (g1 - g0);
        }
    }
    const auto [f0, g0] = pts[pts.size() - 2];
    const auto [f1, g1] = pts.back();
    return f1 + (f1 - f0) * (g - g1) / (g1 - g0);
}
}  // namespace

// Mesh: the pointwise minimum of the dies' clocks at every G any of them lists (an SPMD program runs at its slowest
// die). DESIGN §2.10 "Mesh".
Contour merge_min(const std::vector<Contour>& contours_in) {
    std::vector<Contour> contours;
    for (const auto& c : contours_in) {
        if (!c.empty()) {
            contours.push_back(c);
        }
    }
    if (contours.size() == 1) {
        return contours[0];
    }
    Contour out;
    std::set<Key> keys;
    for (const auto& c : contours) {
        for (const auto& [k, v] : c) {
            keys.insert(k);
        }
    }
    for (const auto& k : keys) {
        std::vector<const std::vector<Point>*> have;
        std::set<double> gs;
        for (const auto& c : contours) {
            auto it = c.find(k);
            if (it != c.end()) {
                have.push_back(&it->second);
                for (const auto& [f, g] : it->second) {
                    gs.insert(g);
                }
            }
        }
        std::vector<Point> pts;
        for (double g : gs) {
            double m = 0;
            bool first = true;
            for (const auto* p : have) {
                const double v = interp(*p, g);
                m = first ? v : std::min(m, v);
                first = false;
            }
            pts.emplace_back(m, g);
        }
        out[k] = pts;
    }
    return out;
}

void apply(const std::vector<Contour>& contours) {
    Contour tdp = tdp_p03t08();
    for (const auto& [k, v] : merge_min(contours)) {
        tdp[k] = v;
    }
    const Model* d = def_model();
    std::lock_guard<std::mutex> lock(g_mu);
    install_default(build(std::move(tdp), d->pin, new_contour_id()));
}

}  // namespace ttnn::experimental::prim::automatmul::clk
