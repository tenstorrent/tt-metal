// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _cost_bands.py (see cost_bands.hpp). Floating-point expressions keep the Python's operation order; parity:
// cpp-op/parity (cost trace replay: lower_bound, estimate_plan and one simulate pass per recorded planner call).
//
// What this file holds: the BANDS model's static parts, priced once per plan or per clock, which cost_bands_sim.cpp's
// pass reads (DESIGN §2.3 Cost model):
// - Geometry: each logical core's NoC position (WeightLayout::phys_x: the column model, the same on every die, DESIGN
//   §2.53 HRV2; else inferred from the east anchor) and the dimension-order routes on the 17 x 12 torus (§1.3, §1.9).
// - build: the program as program5 builds it (readers, members, activation groups, rings; DESIGN §2.3).
// - Multicast resources and conflict sets (mc_resources / mc_sets: route / tree crossings, soft crossings priced by Sim::soft_kf;
//   serial conflicts at factor 1, FIT2b; DESIGN §2.3, §2.18 N7) and mc_hops (MC_WRONG_H).
// - channel_rates: per bank, the channel rate (CH_GBPS capped at 64 B x f) shared over the weight responses' routes by
//   the measured merge rule R (noc::rule_r; DESIGN §2.33 IBW-1 round 10, §2.36 step 3, §2.39 b1), times the
//   request-size efficiency (REQ_A / REQ_B), the door floor T_RESP_MIN when a bank has more than N_VC_RESP readers
//   (DESIGN §2.25), and the ISR-6 credit stalls of standing request queues (credit_extra, DESIGN §2.25 "ISR-6
//   decision"); bank bytes include the activation pages spread evenly over the 8 banks (an assumption,
//   CONSTANTS_REGISTER [A]).
// - port_phases / phase_finish: BANK_PORT_RR, a door serving its router's row and column inputs in turn and the readers
//   behind one input equally (Measured: W9, MEAS_dm s17.3), as piecewise-constant rates per reader.
// - xch_cycles / xchg_cycles: the K-split partial exchange and the fused MLP's exchange (MEAS_dm s9C; DESIGN §2.18 N2,
//   N5).
//
// Every quantity is a closed form or a fixed walk over the plan's readers and routes (no per-request or per-cycle
// simulation). Units as in cost_bands_sim.cpp: cycles, B per cycle, GB/s; channel_rates takes the clock f only through
// the channel cap and the conversion GB/s <-> B per cycle. P7 / P8 memoise the clock-free parts per plan (DESIGN §2.38,
// §2.39).

#include "cost_bands.hpp"
#include "cost_bands_internal.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "clock.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

// R2D5 (DESIGN.md 2.66): debug hook BANDS_GPROG (_debug.py): "1" prices a GATHER plan as program_gather /
// l1s_astream.cpp run it: (a) the activation multicast over the band's own rectangles in one group,
// each multicast in turn (bands_program.cpp: "one group per band over the band's own rectangles (no aside / onerect
// regrouping)"), not the act variant's regrouping (onerect's bounding box / aside's per-rectangle groups); (b) one read
// per contiguous run of a shard row (read_run: IN_MODE 2, KT8 = 0), not one per tile; (c) the single-sender variant at
// P >= 3 (plan_bands variants(): BandsVariant::snd = 1, s_force). Default off (held): it fixes P = 1 GATHER (measured
// within -8 .. +4 % against -20 .. -25 % before) but exposes P = 2's own under-price (-6 .. -14 %), so its moves go to P 2
// where that is measured slower (DESIGN.md 2.66). Read once per debug::set generation, per thread.
bool gather_prog_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("BANDS_GPROG", "") == "1";
        gen = g;
    }
    return on;
}

// TINY4 (DESIGN.md 2.77; ported by TINY11, §2.97): debug hook BANDS_SWAP (_debug.py): "0" / "1" keeps only the BANDS
// variants with the activation on NoC1 (no swap) / on NoC0 (swapped), to time both on one call (A / B only); default ""
// (both). Read once per debug::set generation, per thread.
int bands_swap_force() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local int v = -1;
    if (const uint64_t g = debug::generation(); g != gen) {
        const std::string s = debug::get_or("BANDS_SWAP", "");
        v = s == "0" ? 0 : (s == "1" ? 1 : -1);
        gen = g;
    }
    return v;
}

namespace {

// R2D3 (DESIGN.md 2.62): debug hook BANDS_GSND (_debug.py): "1" prices a BANDS plan over an L1-sharded input as the
// GATHER program runs it (BuildArgs::gather_in: its sender rule, one sender per band at P <= 2 with 32-row tiles, and
// that lone sender's chunk landing serial with its multicast); default off: priced as the interleaved L1 input (four
// senders), held until its moves (GATHER variants on L1-sharded decode calls) are measured. Read once per
// debug::set generation, per thread.
bool gather_snd_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("BANDS_GSND", "") == "1";
        gen = g;
    }
    return on;
}

constexpr double INF = std::numeric_limits<double>::infinity();

// _cost_bands.Consts (defaults)


// Spec: Blackhole's physical Tensix NoC columns (x 1-7 and 10-16; x 0 and 9 are the DRAM columns, x 8 has no workers):
// blackhole_140_arch.yaml (CONSTANTS_REGISTER §3a). GRID_X x GRID_Y = the 17 x 12 NoC torus. DESIGN §1.9.
constexpr std::array<int, 14> PHYS_TENSIX_COLS{1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
constexpr int GRID_X = 17, GRID_Y = 12;

int pmod(int a, int m) { return ((a % m) + m) % m; }
int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }  // a >= 0, b > 0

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

}  // namespace

// ------------------------------------------------------------------------------------------------------- geometry
std::vector<int> phys_columns(int east_anchor, int gx, const std::map<Core, std::array<uint32_t, 4>>& co) {
    static const std::map<int, std::array<int, 3>> missing_for{{6, {7, 14, 16}}, {7, {14, 15, 16}}};
    auto mi = missing_for.find(east_anchor);
    if (mi != missing_for.end()) {
        std::vector<int> good;
        for (int c : PHYS_TENSIX_COLS) {
            if (std::find(mi->second.begin(), mi->second.end(), c) == mi->second.end()) {
                good.push_back(c);
            }
        }
        if (int(good.size()) == gx) {
            return good;
        }
    }
    if (0 <= east_anchor && east_anchor <= 7) {
        std::vector<int> west, east;
        for (int c : PHYS_TENSIX_COLS) {
            if (c < 9 && int(west.size()) < east_anchor) {
                west.push_back(c);
            }
        }
        for (int c : PHYS_TENSIX_COLS) {
            if (c > 9 && int(east.size()) < std::max(0, gx - int(west.size()))) {
                east.push_back(c);
            }
        }
        if (int(west.size() + east.size()) == gx) {
            west.insert(west.end(), east.begin(), east.end());
            return west;
        }
    }
    if (!co.empty()) {
        std::set<int> tx;
        for (const auto& [c, v] : co) {
            tx.insert(int(v[0]));
        }
        if (int(tx.size()) >= gx) {
            return std::vector<int>(tx.begin(), std::next(tx.begin(), gx));
        }
    }
    if (gx <= 14) {
        return translated_cols(gx);
    }
    std::vector<int> r;
    for (int x = 1; x <= gx; ++x) {
        r.push_back(x);
    }
    return r;
}

Geometry::Geometry(int east_anchor_, int gx_, int gy_, const std::map<Core, std::array<uint32_t, 4>>& co_,
                   const std::vector<int>& phys_x_)
    : co(co_) {
    std::set<uint32_t> xs, ys;
    for (const auto& [c, v] : co) {
        xs.insert(c.first);
        ys.insert(c.second);
    }
    gx = xs.empty() ? gx_ : std::max<int>(gx_, xs.size());
    gy = ys.empty() ? gy_ : std::max<int>(gy_, ys.size());
    if (int(phys_x_.size()) >= gx) {  // HRV: the probed die (_cost_bands.Geometry phys_x): the anchor follows from it
        phys_x.assign(phys_x_.begin(), phys_x_.begin() + gx);
        east_anchor_ = int(std::count_if(phys_x.begin(), phys_x.end(), [](int c) { return c < 9; }));
    } else {
        phys_x = phys_columns(east_anchor_, gx, co);
    }
    east_anchor = east_anchor_;
    for (int x = 0; x < gx; ++x) {
        for (int y = 0; y < gy; ++y) {
            const Core c{uint32_t(x), uint32_t(y)};
            auto it = co.find(c);
            const int px = x < int(phys_x.size()) ? phys_x[x] : (it != co.end() ? int(it->second[0]) : x + 1);
            const int py = it != co.end() ? int(it->second[1]) : 2 + y;
            phys_order.emplace_back(c, XY{px, py});
            phys[c] = {px, py};
        }
    }
    for (const auto& [c, v] : co) {
        if (!phys.contains(c)) {
            phys_order.emplace_back(c, XY{int(v[0]), int(v[1])});
            phys[c] = {int(v[0]), int(v[1])};
        }
    }
    for (const auto& [c, v] : co) {
        inv[{int(v[0]), int(v[1])}] = c;
    }
}

int Geometry::hops0(XY s, XY d) { return pmod(d.first - s.first, GRID_X) + pmod(d.second - s.second, GRID_Y); }
int Geometry::hops1(XY s, XY d) { return pmod(s.first - d.first, GRID_X) + pmod(s.second - d.second, GRID_Y); }

std::vector<std::pair<XY, XY>> Geometry::path0(XY s, XY d) {
    std::vector<std::pair<XY, XY>> p;
    int x = s.first, y = s.second;
    while (x != d.first) {
        const int nx = (x + 1) % GRID_X;
        p.push_back({{x, y}, {nx, y}});
        x = nx;
    }
    while (y != d.second) {
        const int ny = (y + 1) % GRID_Y;
        p.push_back({{x, y}, {x, ny}});
        y = ny;
    }
    return p;
}

std::vector<std::pair<XY, XY>> Geometry::path1(XY s, XY d) {
    std::vector<std::pair<XY, XY>> p;
    int x = s.first, y = s.second;
    while (y != d.second) {
        const int ny = pmod(y - 1, GRID_Y);
        p.push_back({{x, y}, {x, ny}});
        y = ny;
    }
    while (x != d.first) {
        const int nx = pmod(x - 1, GRID_X);
        p.push_back({{x, y}, {nx, y}});
        x = nx;
    }
    return p;
}

int east_anchor_of(const WeightLayout& w) {
    std::optional<int> best;
    for (const auto& r : w.readers) {
        if (r[3] == 0 && bands::EP_NOC0[r[2]].first == 9) {
            best = best ? std::min(*best, int(r[0])) : int(r[0]);
        }
    }
    return best.value_or(6);
}

Geometry geometry(const WeightLayout& w) { return Geometry(east_anchor_of(w), w.gx, w.gy, w.co, w.phys_x); }

// P7: the die geometry per thread (it was rebuilt on every simulation, bound and VC assignment): the last 16 layouts'
// geometries, matched on what the constructor reads; a reference stays valid while fewer than 16 others are built
const Geometry& geometry_ref(const WeightLayout& w) {
    struct E {
        int ea, gx, gy;
        std::map<Core, std::array<uint32_t, 4>> co;
        std::vector<int> px;
        std::unique_ptr<Geometry> g;
    };
    thread_local std::array<E, 16> ring;
    thread_local size_t next = 0;
    const int ea = east_anchor_of(w);
    for (auto& e : ring) {
        if (e.g && e.ea == ea && e.gx == int(w.gx) && e.gy == int(w.gy) && e.px == w.phys_x && e.co == w.co) {
            return *e.g;
        }
    }
    E& e = ring[next];
    next = (next + 1) % ring.size();
    e.ea = ea;
    e.gx = int(w.gx);
    e.gy = int(w.gy);
    e.co = w.co;
    e.px = w.phys_x;
    e.g = std::make_unique<Geometry>(ea, w.gx, w.gy, w.co, w.phys_x);
    return *e.g;
}

// HRV2: the broadcast guard's geometries (cost_bands.hpp), per thread: the last 8 layouts', matched on what they read
std::shared_ptr<const std::vector<Geometry>> guard_geometries(const WeightLayout& w) {
    struct E {
        int ea, gx, gy;
        std::map<Core, std::array<uint32_t, 4>> co;
        std::vector<int> px;
        std::vector<std::vector<int>> dpx;
        std::shared_ptr<const std::vector<Geometry>> g;
    };
    thread_local std::array<E, 8> ring;
    thread_local size_t next = 0;
    const int ea = east_anchor_of(w);
    for (auto& e : ring) {
        if (e.g && e.ea == ea && e.gx == int(w.gx) && e.gy == int(w.gy) && e.px == w.phys_x && e.dpx == w.die_phys_x &&
            e.co == w.co) {
            return e.g;
        }
    }
    auto gs = std::make_shared<std::vector<Geometry>>();
    gs->push_back(Geometry(ea, w.gx, w.gy, w.co, w.phys_x));
    for (const auto& px : w.die_phys_x) {
        if (int(px.size()) >= int(w.gx) && !std::equal(px.begin(), px.begin() + w.gx, gs->front().phys_x.begin())) {
            gs->push_back(Geometry(ea, w.gx, w.gy, w.co, px));
        }
    }
    E& e = ring[next];
    next = (next + 1) % ring.size();
    e.ea = ea;
    e.gx = int(w.gx);
    e.gy = int(w.gy);
    e.co = w.co;
    e.px = w.phys_x;
    e.dpx = w.die_phys_x;
    e.g = gs;
    return gs;
}

std::map<uint32_t, uint32_t> door_vcs(const WeightLayout& w, const std::vector<std::pair<Core, uint32_t>>& readers,
                                      int noc_w) {
    const Geometry& die = geometry_ref(w);
    const auto& ep = noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
    std::vector<std::pair<XY, XY>> flows;
    flows.reserve(readers.size());
    for (const auto& [c, b] : readers) {
        flows.emplace_back(die.ph(c), ep[b]);
    }
    const auto v = noc::assign_vcs(noc_w, flows);
    std::map<uint32_t, uint32_t> out;
    for (uint32_t b = 0; b < 8; ++b) {
        auto it = v.find(ep[b]);
        if (it != v.end()) {
            out[b] = uint32_t(it->second);
        }
    }
    return out;
}

std::string dtype_name(const WeightLayout& w) {
    // NAT-4: a float32 weight (4096 B tiles) unpacks to tf32 in SrcA like bf16: the bf16 math tables (fidelity phases);
    // its bytes are priced through w.tb
    return w.tb >= 2048 ? "bf16" : (w.tb == 576 ? "bf4" : "bf8");
}

std::string fid_name(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return "LoFi";
        case Fidelity::HiFi2: return "HiFi2";
        case Fidelity::HiFi4: return "HiFi4";
    }
    return "LoFi";
}

// ------------------------------------------------------------------------------------------------------- build
std::optional<Plan> build(const WeightLayout& w, const CostEpi& epi, const BuildArgs& a) {
    Epilogue e;
    e.act = epi.act;
    e.odt = epi.odt;
    e.idt = epi.idt;
    e.bias = epi.bias;
    e.bdt = epi.bdt;
    e.rm = epi.rm;  // NAT17: the row-major CB in shape5's L1
    const auto sh_ = bands::shape5(w, e, a.M, a.P, a.th, a.cs, a.ks, a.l1b_kb, a.cb_room);
    if (!sh_) {
        return std::nullopt;
    }
    const auto layp_ = bands::layout_ptr(w, a.ks > 1 ? a.ks : a.P, a.cs, a.compact);
    const auto& lay_ = *layp_;
    if (!lay_) {
        return std::nullopt;
    }
    for (const auto& g : lay_->groups) {  // buildable_layout
        for (const auto& [bi, rd, partners] : bands::wstream_readers(g, a.ks)) {
            if (partners.size() > bands::WSTREAM_PARTNER_SLOTS) {
                return std::nullopt;
            }
        }
    }
    Plan pl;
    pl.sh = *sh_;
    pl.lay = *lay_;
    const auto& sh = pl.sh;
    const auto& lay = pl.lay;
    pl.swap = a.swap;
    pl.noc_a = a.swap ? 0 : 1;
    pl.noc_w = a.swap ? 1 : 0;
    pl.th = sh.th;
    pl.m_r = sh.m_r;
    pl.kb = sh.kb;
    pl.NB = sh.NB;
    pl.Da = sh.Da;
    pl.act_tb = sh.act_tb;
    for (const auto& g : lay.groups) {
        for (const auto& c : g.cores) {
            if (!pl.member_w.contains(c)) {
                pl.member_w_order.push_back(c);
            }
            pl.member_w[c] = g.strip.w;
        }
    }
    std::set<uint32_t> wset;
    for (const auto& [c, wd] : pl.member_w) {
        wset.insert(wd);
    }
    const std::vector<uint32_t> widths(wset.begin(), wset.end());
    const auto wr = bands::width_rings(widths, sh.D, sh.NB, sh.kb, sh.spill, sh.KCB, sh.Da);
    if (!wr) {
        return std::nullopt;
    }
    pl.Dw = wr->first;
    pl.KCB = wr->second;
    pl.wslot = bands::ring_slot(widths, pl.Dw, sh.kb, sh.NB);
    std::set<Core> everyone;
    for (const auto& br : lay.rects) {
        for (const auto& r : br.rects) {
            everyone.insert(r.cores.begin(), r.cores.end());
        }
    }
    for (const auto& [c, wd] : pl.member_w) {
        everyone.insert(c);
    }
    pl.bbox = hw::bbox_cores(std::vector<Core>(everyone.begin(), everyone.end()));
    for (size_t gi = 0; gi < lay.groups.size(); ++gi) {
        const auto& g = lay.groups[gi];
        const auto& st = g.strip;
        const uint32_t wb = sh.kb * st.w * w.tb;
        const uint32_t Gw = bands::chunk_blocks(sh.NB, pl.Dw.at(st.w), wb, 49152);
        for (const auto& [bi, rd, partners] : bands::wstream_readers(g, a.ks)) {
            const bool split = a.cs > 1 || st.row_stride;
            double piece = split ? double(std::min<uint32_t>(C::PKT, st.w * w.tb)) : double(C::PKT);
            if (pl.wslot && sh.kb * st.w < pl.wslot && !split) {
                piece = double(wb) / double(ceil_div(wb, C::PKT));
            }
            Reader r;
            r.core = rd;
            r.bank = st.bank;
            r.w = st.w;
            r.blk = wb;
            r.nb = sh.NB;
            r.Gw = Gw;
            r.D = pl.Dw.at(st.w);
            r.partners = partners;
            r.piece = piece;
            r.band = bi;
            // ISR: the division-free row loop for a row-strided strip whose rows fit one packet and whose ring is not
            // slot-padded (wstream fast_rows), else the generic piece loop
            const bool padded = pl.wslot && sh.kb * st.w != pl.wslot && pl.Dw.at(st.w) < sh.NB;
            r.iss = (split && st.w * w.tb <= C::PKT && !padded) ? C::C_ISS_ROW : C::C_ISS_PIECE;
            pl.readers.push_back(std::move(r));
        }
        for (uint32_t bi = 0; bi < g.cores.size(); ++bi) {
            const auto& c = g.cores[bi];
            if (!pl.member_of.contains(c)) {
                pl.member_order.push_back(c);
            }
            pl.member_of[c] = {gi, bi};
        }
    }
    uint32_t wmax = 0;
    for (const auto& [c, wd] : pl.member_w) {
        wmax = std::max(wmax, wd);
    }
    const double strip_b = double(uint64_t(wmax) * sh.Kt * w.tb);
    const double ratio = strip_b / double(uint64_t(sh.NB) * sh.m_r * sh.kb * sh.act_tb);
    uint32_t acap = ratio < 0.6 ? (sh.th < 32 ? 131072 : 65536) : (ratio <= 1.5 ? 65536 : 32768);
    // R2D3 (DESIGN.md 2.62): the GATHER program (a.gather_in) splits the chunks over four senders only for bank-major
    // strips over a long K (bands_program.cpp program_gather's l1_par; w.kt8 > 0 never holds while K is read in natural
    // order, DESIGN §2.7), else one sender per band at P <= 2 with 32-row tiles; the interleaved L1 input (astream_out)
    // splits at P <= 2, NB >= 8 (program5)
    const bool gth = a.gather_in && gather_snd_enabled();  // R2D3: BANDS_GSND
    const bool l1_par = gth ? (a.in_l1 && a.P <= 2 && sh.NB >= 8 && sh.Da >= sh.NB && w.kt8 > 0 &&
                                       uint64_t(sh.Kt) * sh.m_r >= 64)
                                    : (a.in_l1 && a.P <= 2 && sh.NB >= 8);
    if (l1_par) {
        acap = std::min(acap, std::max<uint32_t>(1, sh.NB / 4) * sh.m_r * sh.kb * sh.act_tb);
    }
    pl.Ga = bands::chunk_blocks(sh.NB, sh.Da, sh.m_r * sh.kb * sh.act_tb, acap);
    pl.nchunk = ceil_div(sh.NB, pl.Ga);
    for (uint32_t bi = 0; bi < lay.rects.size(); ++bi) {
        const auto& br = lay.rects[bi];
        std::vector<Core> band_members(br.members.begin(), br.members.end());
        std::stable_sort(band_members.begin(), band_members.end(), [](const Core& x, const Core& y) {
            return std::make_pair(x.second, x.first) < std::make_pair(y.second, y.first);
        });
        std::vector<std::pair<std::vector<Core>, std::vector<bands::Rect>>> groups{{band_members, br.rects}};
        // R2D5 (DESIGN.md 2.66): the GATHER program keeps the band's own rectangles (one group, each rectangle
        // multicast in turn); aside / onerect regroup only the interleaved programs
        const bool g_rects = a.gather_in && gather_prog_enabled();
        if (g_rects) {
        } else if (br.rects.size() > 1 && a.act == "aside") {
            groups.clear();
            for (const auto& r : br.rects) {
                std::set<Core> rc(r.cores.begin(), r.cores.end());
                std::vector<Core> m;
                for (const auto& c : band_members) {
                    if (rc.contains(c)) {
                        m.push_back(c);
                    }
                }
                if (!m.empty()) {
                    groups.push_back({m, {r}});
                }
            }
        } else if (br.rects.size() > 1 && a.act == "onerect") {
            std::vector<uint32_t> xs0, ys0;
            for (const auto& r : br.rects) {
                xs0.push_back(r.noc0[0]);
                xs0.push_back(r.noc0[2]);
                ys0.push_back(r.noc0[1]);
                ys0.push_back(r.noc0[3]);
            }
            const std::array<uint32_t, 4> box{
                *std::min_element(xs0.begin(), xs0.end()), *std::min_element(ys0.begin(), ys0.end()),
                *std::max_element(xs0.begin(), xs0.end()), *std::max_element(ys0.begin(), ys0.end())};
            bands::Rect r;
            r.noc0 = box;
            for (const auto& c : pl.bbox) {
                const auto& v = w.co.at(c);
                if (box[0] <= v[0] && v[0] <= box[2] && box[1] <= v[1] && v[1] <= box[3]) {
                    r.cores.push_back(c);
                }
            }
            groups = {{band_members, {r}}};
        }
        for (const auto& [members, rects] : groups) {
            AGroup ag;
            ag.band = bi;
            ag.members = members;
            ag.rects = rects;
            // (R2D3: GATHER's sender cap, program_gather's gather_senders: four with l1_par or tiny tiles over a
            // sharded input, else act_senders' rule)
            ag.S = bands::act_senders(a.P, sh.th, sh.Da >= sh.NB, gth ? (l1_par || sh.th < 32) : l1_par,
                                      pl.nchunk, members.size());
            if (a.gather_in && a.s_force) {  // R2D5 (DESIGN.md 2.66): program_gather's s_force caps the sender count
                ag.S = std::min(ag.S, a.s_force);
            }
            std::vector<std::vector<Core>> sides;
            size_t longest = 0;
            for (const auto& r : rects) {
                std::set<Core> rc(r.cores.begin(), r.cores.end());
                std::vector<Core> s;
                for (const auto& c : members) {
                    if (rc.contains(c)) {
                        s.push_back(c);
                    }
                }
                longest = std::max(longest, s.size());
                sides.push_back(std::move(s));
            }
            std::vector<Core> order;
            for (size_t i = 0; i < longest; ++i) {
                for (const auto& s : sides) {
                    if (i < s.size()) {
                        order.push_back(s[i]);
                    }
                }
            }
            order = bands::start_corner_order(w, order, rects, pl.noc_a == 1);
            ag.senders.assign(order.begin(), order.begin() + std::min<size_t>(ag.S, order.size()));
            ag.m_valid = a.ks == 1 ? std::min<int>(sh.m_r, int(sh.Mt) - int(bi * sh.m_r)) : int(sh.m_r);
            pl.agroups.push_back(std::move(ag));
        }
    }
    pl.ks = a.ks;
    pl.P = a.P;
    pl.cs = a.cs;
    pl.in_l1 = a.in_l1;
    pl.gather_in = a.in_l1 && a.gather_in && gather_snd_enabled();  // R2D3: BANDS_GSND
    pl.s_forced = a.in_l1 && a.gather_in && a.s_force > 0;          // R2D5
    pl.g_ikw = (a.in_l1 && a.gather_in && gather_prog_enabled()) ? a.in_kw : 0;  // R2D5 (b)
    pl.out_l1 = a.out_l1;
    if (a.out_l1) {
        pl.out_geo = epi.out_geo;  // ISR-5 (_cost_bands.build out_geo)
    }
    pl.spill = sh.spill;
    pl.M = a.M;
    pl.act = a.act;
    pl.compact = a.compact;
    return pl;
}

// ------------------------------------------------------------------------------------------------------- helpers
namespace {

using LinkT = std::tuple<int, XY, XY>;

std::array<int, 4> rect_phys(const Geometry& die, const std::array<uint32_t, 4>& r) {
    const XY a = die.ph(die.inv.at({int(r[0]), int(r[1])}));
    const XY b = die.ph(die.inv.at({int(r[2]), int(r[3])}));
    return {a.first, a.second, b.first, b.second};
}

std::pair<std::set<LinkT>, std::set<LinkT>> reserved_links(
    const Geometry& die, XY src, const std::array<uint32_t, 4>& rect, int noc) {
    const auto [px0, py0, px1, py1] = rect_phys(die, rect);
    const XY sc = noc == 0 ? XY{px0, py0} : XY{px1, py1};
    std::set<LinkT> route, links;
    for (const auto& [a, b] : (noc == 0 ? Geometry::path0(src, sc) : Geometry::path1(src, sc))) {
        route.insert({noc, a, b});
    }
    if (noc == 0) {
        for (int x = px0; x < px1; ++x) {
            links.insert({0, {x, py0}, {x + 1, py0}});
        }
        for (int x = px0; x <= px1; ++x) {
            for (int y = py0; y < py1; ++y) {
                links.insert({0, {x, y}, {x, y + 1}});
            }
        }
    } else {
        for (int y = py1; y > py0; --y) {
            links.insert({1, {px1, y}, {px1, y - 1}});
        }
        for (int y = py0; y <= py1; ++y) {
            for (int x = px1; x > px0; --x) {
                links.insert({1, {x, y}, {x - 1, y}});
            }
        }
    }
    return {route, links};
}

}  // namespace

namespace detail_api {

double mc_hops(const Geometry& die, const Core& sender, const std::array<uint32_t, 4>& rect, int noc) {
    const auto [px0, py0, px1, py1] = rect_phys(die, rect);
    const XY s = die.ph(sender);
    const int span = (px1 - px0) + (py1 - py0);
    const int route = noc == 0 ? Geometry::hops0(s, {px0, py0}) + span : Geometry::hops1(s, {px1, py1}) + span;
    return std::min(double(route), C::MC_WRONG_H);
}

McRes mc_resources(const Geometry& die, const Plan& pl, const std::vector<AGroup>& groups) {
    std::vector<std::pair<int, int>> keys;
    std::vector<std::set<LinkT>> routes, trees;
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        const auto& g = groups[gi];
        for (int ri = 0; ri < int(g.rects.size()); ++ri) {
            keys.push_back({gi, ri});
            std::set<LinkT> rs, ts;
            for (const auto& s : g.senders) {  // MC_CONFLICT
                auto [a, b] = reserved_links(die, die.ph(s), g.rects[ri].noc0, pl.noc_a);
                rs.insert(a.begin(), a.end());
                ts.insert(b.begin(), b.end());
            }
            routes.push_back(std::move(rs));
            trees.push_back(std::move(ts));
        }
    }
    std::vector<int> parent(keys.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::map<LinkT, int> owner;
    for (int i = 0; i < int(trees.size()); ++i) {
        for (const auto& l : trees[i]) {
            const int j = owner.emplace(l, i).first->second;
            if (j != i) {
                parent[find(i)] = find(j);
            }
        }
    }
    for (int i = 0; i < int(routes.size()); ++i) {
        for (const auto& l : routes[i]) {
            auto it = owner.find(l);
            if (it != owner.end() && it->second != i) {
                parent[find(i)] = find(it->second);
            }
        }
    }
    McRes out;
    std::map<LinkT, int> rown, sown;  // MC_ROUTE_ROUTE
    for (int i = 0; i < int(routes.size()); ++i) {
        const bool multi = groups[keys[i].first].rects.size() > 1;  // MC_RR_SINGLE_RECT
        for (const auto& l : routes[i]) {
            if (multi) {
                const int j = sown.emplace(l, i).first->second;
                if (keys[j].first != keys[i].first) {
                    out.soft.insert(keys[i]);
                    out.soft.insert(keys[j]);
                    out.soft_x[keys[i].first].insert(keys[j].first);
                    out.soft_x[keys[j].first].insert(keys[i].first);
                }
                continue;
            }
            const int j = rown.emplace(l, i).first->second;
            if (j != i) {
                parent[find(i)] = find(j);
            }
        }
    }
    if (groups.size() > 1 && pl.Da < pl.NB && pl.act == "aside") {  // MC_XCRED
        const int noc = pl.noc_a;
        std::vector<std::set<LinkT>> cred;
        for (const auto& g : groups) {
            std::set<LinkT> ls;
            for (const auto& s : g.senders) {
                const XY dst = die.ph(s);
                for (const auto& m : g.members) {
                    const XY src = die.ph(m);
                    if (src != dst) {
                        for (const auto& [a, b] : (noc == 1 ? Geometry::path1(src, dst) : Geometry::path0(src, dst))) {
                            ls.insert({noc, a, b});
                        }
                    }
                }
            }
            cred.push_back(std::move(ls));
        }
        for (int i = 0; i < int(keys.size()); ++i) {
            for (int j = 0; j < int(keys.size()); ++j) {
                const auto& ki = keys[i];
                const auto& kj = keys[j];
                if (ki.first == kj.first || groups[ki.first].band != groups[kj.first].band || find(i) == find(j)) {
                    continue;
                }
                bool hit = false;
                for (const auto& l : cred[ki.first]) {
                    if (trees[j].contains(l) || routes[j].contains(l)) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    out.xc.insert(ki);
                    out.xc.insert(kj);
                    parent[find(i)] = find(j);
                }
            }
        }
    }
    for (int i = 0; i < int(keys.size()); ++i) {
        out.res[keys[i]] = find(i);
    }
    return out;
}

MSet mc_sets(const McRes& r) {
    MSet out;
    std::map<int, std::vector<std::pair<int, int>>> members;
    for (const auto& [k, id] : r.res) {
        members[id].push_back(k);
    }
    for (const auto& [k, id] : r.res) {
        std::set<int> hp, grp;
        for (const auto& kk : members[id]) {
            grp.insert(kk.first);
            if (kk.first < k.first && !(r.xc.contains(k) && r.xc.contains(kk))) {
                hp.insert(kk.first);
            }
        }
        out.hp[k] = std::vector<int>(hp.begin(), hp.end());
        if (grp.size() > 1) {
            // FIT2b (DESIGN.md 2.48): conflicting linked streams run serially (MEAS_dm s10.5: one holds its path
            // reservation for its whole stream while the other waits), factor 1; MC_CONFLICT_K 1.04 (the residue over the
            // serial sum, no mechanism) removed
            out.rk[k] = {id, 1.0};
        } else {
            out.rk[k] = {id, 1.0};  // (soft crossings: the Sim's soft_kf, FIT2b)
        }
    }
    return out;
}

// TINY4 (DESIGN.md 2.77 (d); ported by TINY11, §2.97): the swapped variant (pl.noc_w 1) streams its weight from the
// banks' NoC1 doors (noc::EP_NOC1, tt-metal's worker_endpoint subchannel 1) on NoC1's routes (y first, then x): its
// busiest link loads the same way (was 0: no link term for a NoC1 weight; Galaxy 294411 zones, t8_m1_k5120_n512_bf4: the
// swapped variant's weight reads ran 5-15 % longer and its span 11 % longer than the unswapped one priced equal). Debug hook
// BANDS_NOC1L=0: without it (0 for a NoC1 weight, as before)
double link_load(const Geometry& die, const Plan& pl) {
    if (pl.noc_w != 0 && (hw::bands_head_scope() || debug::get_or("BANDS_NOC1L", "") == "0")) {  // (TINY12: walk)
        return 0.0;
    }
    std::map<std::pair<XY, XY>, int64_t> load;
    for (const auto& r : pl.readers) {
        const XY ep = pl.noc_w == 0 ? XY{bands::EP_NOC0[r.bank].first, bands::EP_NOC0[r.bank].second}
                                    : XY{noc::EP_NOC1[r.bank].first, noc::EP_NOC1[r.bank].second};
        const int64_t nbytes = int64_t(r.blk) * r.nb;
        for (const auto& l : (pl.noc_w == 0 ? Geometry::path0(ep, die.ph(r.core)) : Geometry::path1(ep, die.ph(r.core)))) {
            load[l] += nbytes;
        }
    }
    int64_t m = 0;
    bool any = false;
    for (const auto& [l, v] : load) {
        m = any ? std::max(m, v) : v;
        any = true;
    }
    return any ? double(m) : 0.0;
}

// port_share: {port: [reader indices]} in first-seen order
std::vector<std::pair<int, double>> port_share(
    const std::vector<std::pair<std::string, std::vector<int>>>& act,
    double rate,
    const std::map<int, double>& caps,
    const std::map<int, double>& piece) {
    std::vector<std::pair<int, double>> fixed;
    std::set<int> fixed_set;
    double R = rate;
    while (true) {
        std::vector<std::vector<int>> live;
        for (const auto& [p, g] : act) {
            std::vector<int> l;
            for (int i : g) {
                if (!fixed_set.contains(i)) {
                    l.push_back(i);
                }
            }
            if (!l.empty()) {
                live.push_back(std::move(l));
            }
        }
        if (live.empty()) {
            return fixed;
        }
        double wsum = 0;
        for (const auto& g : live) {
            for (int i : g) {
                wsum += piece.at(i) / double(live.size()) / double(g.size());
            }
        }
        std::vector<std::pair<int, double>> r_i;
        for (const auto& g : live) {
            for (int i : g) {
                r_i.emplace_back(i, R * piece.at(i) / double(live.size()) / double(g.size()) / wsum);
            }
        }
        std::vector<std::pair<int, double>> over;
        for (const auto& [i, v] : r_i) {
            auto it = caps.find(i);
            if (v > (it != caps.end() ? it->second : INF)) {
                over.emplace_back(i, it->second);
            }
        }
        if (over.empty()) {
            for (const auto& [i, v] : fixed) {  // r_i.update(fixed)
                bool found = false;
                for (auto& [j, u] : r_i) {
                    if (j == i) {
                        u = v;
                        found = true;
                    }
                }
                if (!found) {
                    r_i.emplace_back(i, v);
                }
            }
            return r_i;
        }
        double so = 0;
        for (const auto& [i, v] : over) {
            fixed.emplace_back(i, v);
            fixed_set.insert(i);
            so += v;
        }
        R -= so;
    }
}

}  // namespace detail_api

namespace {
using Phases = std::vector<std::pair<double, double>>;

}  // namespace

namespace detail_api {
std::map<int, Phases> port_phases(
    const Geometry& die,
    const Plan& pl,
    const std::array<double, 8>& ch_b,
    const std::array<double, 8>& bank_eff,
    double stretch,
    const std::map<int, double>& caps) {
    std::map<int, Phases> out;
    for (uint32_t b = 0; b < 8; ++b) {
        std::vector<int> idx;
        for (int i = 0; i < int(pl.readers.size()); ++i) {
            if (pl.readers[i].bank == b) {
                idx.push_back(i);
            }
        }
        if (idx.empty()) {
            continue;
        }
        int64_t sb = 0;
        for (int i : idx) {
            sb += int64_t(pl.readers[i].blk) * pl.readers[i].nb;
        }
        double rate = ch_b[b] * 1e3 * double(sb) / std::max(bank_eff[b], 1.0);
        rate /= stretch;
        const int ey = bands::EP_NOC0[b].second;
        std::map<int, std::string> port;
        std::vector<std::pair<int, double>> left;  // insertion order
        std::map<int, double> piece;
        for (int i : idx) {
            port[i] = (pl.noc_w == 1 || die.ph(pl.readers[i].core).second == ey) ? "row" : "col";
            left.emplace_back(i, double(int64_t(pl.readers[i].blk) * pl.readers[i].nb));
            piece[i] = pl.readers[i].piece;
        }
        double t = 0.0;
        std::map<int, Phases> ph;
        for (int i : idx) {
            ph[i] = {};
        }
        while (!left.empty()) {
            std::vector<std::pair<std::string, std::vector<int>>> act;
            for (const auto& [i, v] : left) {
                bool put = false;
                for (auto& [p, g] : act) {
                    if (p == port[i]) {
                        g.push_back(i);
                        put = true;
                    }
                }
                if (!put) {
                    act.push_back({port[i], {i}});
                }
            }
            const auto r_i = port_share(act, rate, caps, piece);
            std::map<int, double> rmap;
            for (const auto& [i, v] : r_i) {
                rmap[i] = v;
                auto& p = ph[i];
                if (p.empty() || p.back().second != v) {
                    p.emplace_back(t, v);
                }
            }
            double dt = INF;
            bool first = true;
            for (const auto& [i, v] : r_i) {
                double lv = 0;
                for (const auto& [j, l] : left) {
                    if (j == i) {
                        lv = l;
                    }
                }
                const double q = lv / v;
                dt = first ? q : std::min(dt, q);
                first = false;
            }
            t += dt;
            std::vector<std::pair<int, double>> keep;
            for (auto [i, l] : left) {
                const double ri = rmap.at(i);
                l -= ri * dt;
                if (!(l <= 1e-6 * std::max(1.0, ri))) {
                    keep.emplace_back(i, l);
                }
            }
            left = std::move(keep);
        }
        for (auto& [i, p] : ph) {
            out[i] = std::move(p);
        }
    }
    return out;
}

double phase_finish(const Phases& ph, double t0, double nbytes) {
    double t = t0;
    for (size_t k = 0; k < ph.size(); ++k) {
        const auto [ts, r] = ph[k];
        const double te = k + 1 < ph.size() ? ph[k + 1].first : INF;
        if (te <= t) {
            continue;
        }
        const double cap = (te - std::max(t, ts)) * r;
        if (nbytes <= cap) {
            return std::max(t, ts) + nbytes / r;
        }
        nbytes -= cap;
        t = te;
    }
    return t;
}

}  // namespace detail_api

double xch_cycles(double nbytes, double hops, double share_bclk) {
    // idle: XCH_FIX + XCH_PER_2K per 2 KB (MEAS_dm s9C, 8 pairs on NoC0, nothing else running); under the weight readers'
    // load its data moves at the exchange flow's share of its busiest link where that is below the idle rate (replaces
    // XCH_WORST, s9C's slowest-core / idle load factors 1.52-2.30); then the semaphore increment (replaces XCH_SEM 220,
    // an estimate): one atomic's issue, its one-way trip and its service at the target, as xchg_cycles' sig
    const double data = std::max(C::XCH_PER_2K * nbytes / 2048, nbytes / share_bclk);
    return C::XCH_FIX + data + noc::C_ATOM_ISS + noc::lat_oneway(hops) + noc::ATOM_TGT;
}

double xchg_cycles(
    double nw, double hops, double tile_bytes, double chunk_bytes, double H_mc, double dests, bool spread,
    double ahead_chunks) {
    const double wr = noc::C_ISS_FLOOR + double(noc::flits(tile_bytes)) + 2 * noc::lat_oneway(hops);
    const double sig = noc::C_ATOM_ISS + noc::lat_oneway(hops) + noc::ATOM_TGT * (spread ? 1 : nw);
    const double npg = std::max(1.0, std::ceil(chunk_bytes / 2048)) * std::max(1.0, ahead_chunks);
    const double rd = noc::lat_read(0, {0, 0}, {int(hops), 0}, 2048) +
                      (npg - 1) * std::max(noc::c_iss("astream_l1"), double(noc::flits(2048)));
    const double mc = noc::mc_linked_run(chunk_bytes, H_mc, dests);
    return wr + sig + rd + mc;
}

namespace {
// ISR-6 (_cost_bands.standing_requests / standing_at / credit_extra). A door's requests beyond REQ_DOOR_ACC fill its
// request tree from the door backwards (links in order of distance, each split equally among the readers behind it that
// still have requests to place, REQ_VC_BUF per (VC, dateline) slot); pass 2 caps a link pass 1 filled past NOC_LOW at
// NOC_LOW / slots per slot. The backlog B0 stands while the readers have more than their in-flight requests left and
// then shrinks with the door's remaining requests: B(u) = min(B0, R (1 - u) - REQ_DOOR_ACC).
// credit_extra evaluates the standing backlog at CREDIT_NU points of the stream: a numerical resolution, not a device
// constant
constexpr int CREDIT_NU = 32;
using LinkKey = std::array<int, 4>;
struct StandEnt {
    uint32_t bank;
    std::pair<int, int> slot;  // (vc, dateline)
    double prior, put;
};
using DoorBR = std::map<uint32_t, std::pair<double, double>>;  // bank -> (B0, R)

std::pair<double, size_t> standing_at(const std::vector<StandEnt>& ents, const DoorBR& doors, double u) {
    const double buf = double(noc::REQ_VC_BUF);
    std::map<std::pair<int, int>, double> sl;
    for (const auto& e : ents) {
        const auto& [b0, R] = doors.at(e.bank);
        const double back = std::min(b0, R * (1.0 - u) - noc::REQ_DOOR_ACC);
        const double v = std::min(e.put, std::max(0.0, back - e.prior));
        double& x = sl[e.slot];
        x = std::min(buf, x + v);
    }
    double tot = 0.0;
    for (const auto& [k, v] : sl) {
        tot += v;
    }
    return {tot, sl.size()};
}

std::pair<std::map<LinkKey, std::vector<StandEnt>>, DoorBR> standing_requests(
    const WeightLayout& w, const Geometry& die, const Plan& pl) {
    std::vector<std::pair<Core, uint32_t>> rd;
    rd.reserve(pl.readers.size());
    for (const auto& r : pl.readers) {
        rd.emplace_back(r.core, r.bank);
    }
    const auto vcs = door_vcs(w, rd, 0);
    struct Tree {
        uint32_t bank = 0;
        int vc = 0;
        std::vector<double> q;
        std::map<std::array<int, 6>, std::vector<int>> order;
    };
    std::vector<Tree> trees;
    DoorBR doors;
    for (uint32_t b = 0; b < 8; ++b) {
        Tree t;
        t.bank = b;
        double R = 0.0;
        int i = 0;
        for (const auto& r : pl.readers) {
            if (r.bank != b) {
                continue;
            }
            const int64_t nblk = std::min<int64_t>({int64_t(C::DEPTH), int64_t(r.nb), int64_t(r.D)});
            t.q.push_back(std::max(1.0, double(nblk * int64_t(r.blk)) / std::max(1.0, r.piece)));
            R += double(int64_t(r.blk) * r.nb) / r.piece;
            const auto rt = noc::route(0, die.ph(r.core), noc::EP_NOC0[b]);
            const auto dl = noc::req_dateline(0, rt);
            std::vector<std::pair<noc::Link, int>> hops;
            for (size_t k = 0; k < rt.size(); ++k) {
                if (rt[k].kind == noc::Link::Hop) {
                    hops.emplace_back(rt[k], dl[k]);
                }
            }
            std::reverse(hops.begin(), hops.end());
            for (size_t k = 0; k < hops.size(); ++k) {
                const auto& l = hops[k].first;
                t.order[{int(k), l.a.first, l.a.second, l.b.first, l.b.second, hops[k].second}].push_back(i);
            }
            ++i;
        }
        if (i == 0) {
            continue;
        }
        t.vc = int(vcs.at(b));
        double b0 = 0.0;
        for (double v : t.q) {
            b0 += v;
        }
        doors[b] = {b0 - noc::REQ_DOOR_ACC, R};
        trees.push_back(std::move(t));
    }
    const double buf = double(noc::REQ_VC_BUF);
    auto run = [&](const std::map<LinkKey, double>& caps) {
        std::map<LinkKey, std::vector<StandEnt>> cred;
        for (const auto& t : trees) {
            double back = doors.at(t.bank).first;
            std::vector<double> rem = t.q;
            double prior = 0.0;
            for (const auto& [key, us] : t.order) {
                if (back <= 0) {
                    break;
                }
                const LinkKey l{key[1], key[2], key[3], key[4]};
                const auto it = caps.find(l);
                double room = std::min(it != caps.end() ? it->second : buf, back);
                std::vector<int> act;
                for (int u : us) {
                    if (rem[u] > 0) {
                        act.push_back(u);
                    }
                }
                double put = 0.0;
                while (room > 0 && !act.empty()) {
                    const double g = room / double(act.size());
                    std::vector<int> nxt;
                    for (int u : act) {
                        const double x = std::min(g, rem[u]);
                        rem[u] -= x;
                        put += x;
                        room -= x;
                        if (rem[u] > 0) {
                            nxt.push_back(u);
                        }
                    }
                    if (nxt.size() == act.size()) {
                        break;
                    }
                    act = std::move(nxt);
                }
                back -= put;
                if (put > 0) {
                    cred[l].push_back({t.bank, {t.vc, key[5]}, prior, put});
                    prior += put;
                }
            }
        }
        return cred;
    };
    const auto c1 = run({});
    std::map<LinkKey, double> cap2;
    for (const auto& [l, ents] : c1) {
        const auto [tot, n] = standing_at(ents, doors, 0.0);
        if (tot > noc::NOC_LOW) {
            cap2[l] = std::min(buf, double(noc::NOC_LOW) / double(n));
        }
    }
    return {run(cap2), doors};
}

// A response crossing NoC0 link l holds at most W = NOC_LOW - (standing request flits on l) credits there before l
// turns to low-throughput mode: it streams at most W flits per credit loop (L_HOP + NOC_CREDIT); below the bank's own
// pace its time grows to flits / rate. Evaluated at CREDIT_NU points of the stream. -> extra AICLK cycles per bank
// PSF step 3: what credit_extra needs that does not depend on the channel rates or the clock (the standing requests,
// each reader's NoC0 response links that hold some), memoised per thread on the readers' banks, physical cores and
// block shapes (all standing_requests reads)
struct CreditPre {
    std::map<LinkKey, std::vector<StandEnt>> cred;
    DoorBR doors;
    std::vector<std::vector<const std::vector<StandEnt>*>> ents;  // per reader
    // per reader, per stream point u_j: the least credit-loop rate over its links holding standing requests
    // (max(1, NOC_LOW - standing) / (L_HOP + NOC_CREDIT); independent of the clock and the channel rates)
    std::vector<std::array<double, CREDIT_NU>> cap;
};
struct VecHash {
    size_t operator()(const std::vector<int64_t>& v) const noexcept {
        uint64_t h = 0xCBF29CE484222325ull;
        for (int64_t x : v) {
            h = (h ^ uint64_t(x)) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        return size_t(h);
    }
};
const CreditPre& credit_pre(const WeightLayout& w, const Geometry& die, const Plan& pl) {
    std::vector<int64_t> key;
    key.reserve(pl.readers.size() * 7);
    for (const auto& r : pl.readers) {
        const auto ph = die.ph(r.core);
        int64_t pb;
        std::memcpy(&pb, &r.piece, sizeof pb);
        key.insert(key.end(), {int64_t(r.bank), ph.first, ph.second, int64_t(r.blk), int64_t(r.nb), int64_t(r.D), pb});
    }
    thread_local std::unordered_map<std::vector<int64_t>, std::unique_ptr<CreditPre>, VecHash> memo;
    auto& slot = memo[key];
    if (!slot) {
        slot = std::make_unique<CreditPre>();
        std::tie(slot->cred, slot->doors) = standing_requests(w, die, pl);
        for (const auto& r : pl.readers) {
            auto& e = slot->ents.emplace_back();
            for (const auto& l : noc::route(0, noc::EP_NOC0[r.bank], die.ph(r.core))) {
                if (l.kind != noc::Link::Hop) {
                    continue;
                }
                const auto it = slot->cred.find(LinkKey{l.a.first, l.a.second, l.b.first, l.b.second});
                if (it != slot->cred.end() && !it->second.empty()) {
                    e.push_back(&it->second);
                }
            }
            auto& cp = slot->cap.emplace_back();
            const double tl = double(noc::L_HOP + noc::NOC_CREDIT);
            for (int j = 0; j < CREDIT_NU; ++j) {
                const double u = (j + 0.5) / CREDIT_NU;
                double rate = std::numeric_limits<double>::infinity();
                for (const auto* el : e) {
                    const auto [tot, ns] = standing_at(*el, slot->doors, u);
                    (void)ns;
                    rate = std::min(rate, std::max(1.0, double(noc::NOC_LOW) - tot) / tl);
                }
                cp[size_t(j)] = rate;
            }
        }
    }
    return *slot;
}

const CreditPre& credit_pre_of(const WeightLayout& w, const Geometry& die, const Plan& pl);
std::array<double, 8> credit_extra(
    const WeightLayout& w, const Geometry& die, const Plan& pl, const std::array<double, 8>& ch_b, double f) {
    const auto& pre = credit_pre_of(w, die, pl);
    std::array<double, 8> out{};
    for (uint32_t b = 0; b < 8; ++b) {
        double e = 0.0;
        const double chc = ch_b[b] / f;
        for (size_t ri = 0; ri < pl.readers.size(); ++ri) {
            const auto& r = pl.readers[ri];
            if (r.bank != b) {
                continue;
            }
            const double fl = double(noc::flits(r.piece));
            const double ln = r.piece / chc;
            const double pace = fl / ln;
            const auto& ents = pre.ents[ri];
            if (ents.empty()) {
                continue;
            }
            const double n = double(int64_t(r.blk) * r.nb) / r.piece;
            for (int j = 0; j < CREDIT_NU; ++j) {
                const double rate = std::min(pace, pre.cap[ri][size_t(j)]);
                if (rate < pace) {
                    e += n / CREDIT_NU * (fl / rate - ln);
                }
            }
        }
        out[b] = e;
    }
    return out;
}
}  // namespace

// P8 (DESIGN.md 2.39): what channel_rates reads that does not depend on the clock, kept on the plan so that its clock
// iterations, its lower bound and its estimate do not rebuild the memo keys (the readers' banks and cores): the rule R
// walk's flows with its results by channel cap (shared by the plans with the same readers), credit_pre's entry
struct RuleMemo {
    noc::RulePrep prep;  // the rule R walk's structure over the weight responses' routes
    std::map<double, std::vector<double>> by_cap;  // the cap rounded to 1/256 B/clk -> rates
    // PLAN2 (DESIGN.md 2.118): the planner's threads share a plan's memo (the BANDS walk's estimates run on any of
    // them): by_cap is read and filled under mu (entries are never dropped, so a found entry stays valid)
    std::mutex mu;
};
struct PlanRates {
    std::shared_ptr<RuleMemo> rule;
    const void* credit = nullptr;  // credit_pre's entry (a CreditPre; that memo never drops entries)
};
namespace {
PlanRates& rates_of(const Plan& pl) {
    if (!pl.rates) {
        pl.rates = std::make_shared<PlanRates>();
    }
    return *pl.rates;
}
struct I32Hash {
    size_t operator()(const std::vector<int32_t>& v) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int32_t x : v) {
            h = (h ^ uint64_t(uint32_t(x))) * 0x100000001B3ull;
        }
        h ^= h >> 31;
        return size_t(h * 0xBF58476D1CE4E5B9ull);
    }
};
const CreditPre& credit_pre_of(const WeightLayout& w, const Geometry& die, const Plan& pl) {
    PlanRates& pr = rates_of(pl);
    if (!pr.credit) {
        pr.credit = &credit_pre(w, die, pl);
    }
    return *static_cast<const CreditPre*>(pr.credit);
}
}  // namespace

std::pair<std::array<double, 8>, std::array<double, 8>> channel_rates(
    const WeightLayout& w, const Geometry& die, const Plan& pl, double f) {
    double ch = pl.noc_w == 0 ? C::CH_GBPS : C::CH_GBPS_NOC1;
    ch = std::min(ch, C::EP_B_PER_CLK * f);
    std::array<double, 8> bank_b{};
    for (const auto& r : pl.readers) {
        bank_b[r.bank] += double(int64_t(r.blk) * r.nb);
    }
    std::array<double, 8> ch_b;
    ch_b.fill(ch);
    // FIT2b (DESIGN.md 2.48): NoC1 at the door's per-read floor beyond a 16 KB packet's bytes (req_a_rd1), in place of
    // REQ_A_CYC 5
    const double ra = pl.noc_w == 0 ? C::REQ_A_RD : C::req_a_rd1(double(C::PKT), C::CH_GBPS_NOC1 / f);
    const double eff16 = (C::PKT / C::REQ_B) / (ra + C::PKT / C::REQ_B);
    std::array<double, 8> mm{};
    if (!pl.readers.empty()) {  // CH_NOC: _noc.portfair over the weight responses' routes and the channels
        const auto& ep = pl.noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
        const double fk_ = f * 1e3;
        const double chb = ch * 1e3 / fk_;
        PlanRates& pr = rates_of(pl);
        if (!pr.rule) {
            std::vector<int32_t> key{int32_t(pl.noc_w)};
            for (const auto& r : pl.readers) {
                const auto ph = die.ph(r.core);
                key.insert(key.end(), {int32_t(r.bank), ph.first, ph.second});
            }
            thread_local std::unordered_map<std::vector<int32_t>, std::shared_ptr<RuleMemo>, I32Hash> memo;
            auto mi = memo.find(key);
            if (mi == memo.end()) {
                auto rm = std::make_shared<RuleMemo>();
                noc::Flows flows;
                for (const auto& r : pl.readers) {
                    noc::Route rt{noc::Link::ch(int(r.bank))};
                    const auto rr = noc::route(pl.noc_w, ep[r.bank], die.ph(r.core));
                    rt.insert(rt.end(), rr.begin(), rr.end());
                    flows.emplace_back(std::move(rt), 1e9);
                }
                rm->prep = noc::rule_prep(flows);
                if (memo.size() >= 4096) {
                    memo.clear();
                }
                mi = memo.emplace(std::move(key), std::move(rm)).first;
            }
            pr.rule = mi->second;
        }
        // _portfair_cached: every channel pseudo-link at the cap rounded to 1/256 B/clk (Python round: ties to even),
        // LINK_B elsewhere; PSF step 3: the weight responses' rates by the measured merge rule R (noc::rule_r)
        const double q = std::nearbyint(chb * 256) / 256;
        const std::vector<double>* rrp = nullptr;
        {
            std::lock_guard<std::mutex> g(pr.rule->mu);
            auto it = pr.rule->by_cap.find(q);
            if (it != pr.rule->by_cap.end()) {
                rrp = &it->second;
            }
        }
        if (rrp == nullptr) {
            noc::Caps c;
            for (const auto& r : pl.readers) {
                c.special[noc::Link::ch(int(r.bank))] = q;
            }
            auto v = noc::rule_run(pr.rule->prep, c);  // (a function of (prep, cap): any thread's value is the same)
            std::lock_guard<std::mutex> g(pr.rule->mu);
            rrp = &pr.rule->by_cap.emplace(q, std::move(v)).first->second;
        }
        const auto& rr = *rrp;
        for (size_t i = 0; i < pl.readers.size(); ++i) {
            mm[pl.readers[i].bank] += rr[i] * fk_ / 1e3;
        }
    }
    for (uint32_t b = 0; b < 8; ++b) {
        double tot = 0, occ = 0;
        int nrd = 0;
        for (const auto& r : pl.readers) {
            if (r.bank != b) {
                continue;
            }
            ++nrd;
            const double bn = double(int64_t(r.blk) * r.nb);
            tot += bn;
            occ += bn * (ra / r.piece + 1.0 / C::REQ_B);
        }
        if (nrd == 0) {
            continue;
        }
        ch_b[b] = std::min(ch, mm[b]) * (tot / C::REQ_B) / occ / eff16;
        if (nrd > noc::N_VC_RESP) {
            // ISR: more readers than response VC numbers: each response holds the door for at least T_RESP_MIN AICLK
            // cycles (its bytes at the channel rate when longer): the bank runs at the slower of the two
            const double chc = ch_b[b] / f;  // B / AICLK
            double door = 0;
            for (const auto& r : pl.readers) {
                if (r.bank == b) {
                    door += double(int64_t(r.blk) * r.nb) / r.piece * std::max(r.piece / chc, C::T_RESP_MIN);
                }
            }
            ch_b[b] = std::min(ch_b[b], tot / door * f);
        }
    }
    if (pl.noc_w == 0 && !pl.readers.empty()) {
        // ISR-6: a door whose responses cross a link held by other standing request queues streams slower there
        const auto ext = credit_extra(w, die, pl, ch_b, f);
        for (int b = 0; b < 8; ++b) {
            if (ext[b] > 0) {
                ch_b[b] = bank_b[b] / (bank_b[b] / ch_b[b] + ext[b] / f);
            }
        }
    }
    double act_dram = 0.0;
    if (!pl.in_l1) {
        int64_t s = 0;
        for (const auto& g : pl.agroups) {
            s += int64_t(g.m_valid) * pl.kb * pl.NB * pl.act_tb;
        }
        act_dram = double(s);
    }
    std::array<double, 8> be;
    for (int b = 0; b < 8; ++b) {
        be[b] = bank_b[b] + act_dram / 8;
    }
    return {ch_b, be};
}

namespace {
std::atomic<bool> g_wlat_start{false};
std::atomic<bool> g_galaxy{false};  // TINY18
}  // namespace
bool wlat_start() { return g_wlat_start.load(std::memory_order_relaxed); }
void set_wlat_start(bool on) {
    g_wlat_start.store(on, std::memory_order_relaxed);
    if (on) {
        g_galaxy.store(true, std::memory_order_relaxed);  // TINY18: only a Galaxy setup turns WLAT_START on
    }
}
bool galaxy() { return g_galaxy.load(std::memory_order_relaxed); }
void set_galaxy(bool on) { g_galaxy.store(on, std::memory_order_relaxed); }

}  // namespace ttnn::experimental::prim::automatmul::cost
