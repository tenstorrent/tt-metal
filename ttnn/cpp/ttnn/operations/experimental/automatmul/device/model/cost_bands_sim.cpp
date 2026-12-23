// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _cost_bands.simulate / lower_bound / estimate_plan (the engine model), default switches only (see
// cost_bands.hpp). The Python closures become members of Sim; their lazy, recursive evaluation order is kept (it decides
// what a look-ahead sees: a compute not simulated yet reads as None).
//
// What it prices: one BANDS program (cost_bands.hpp) at a given AICLK f (Sim::run, one pass), its lower bound, its
// launch floor and its estimate at the TDP clock (estimate_plan). DESIGN §2.3 (Cost model), §2.18 (N2-N16, R1, BSM,
// BSM2), §2.25 (ISR), §2.38-2.39 (P7 / P8).
//
// Order of one pass (Sim::run): setup -> chains -> tails.
// - Setup: each bank's channel rate and bytes (channel_rates: the measured merge rule R over the weight responses'
//   routes, request-size efficiency, the door floor T_RESP_MIN, ISR-6 credit stalls), the hot-link stretch, each
//   reader's port phases (BANK_PORT_RR) capped by its issue loop, its first-response latency (l_first, WLAT_NOC),
//   identical readers merged into one representative per class (exact), the multicast resources and conflict sets.
//
// - Chains (Sim::closed, the default since P7, DESIGN §2.38 step 2): each stream is a line, first arrival plus a
//   period. Weight block b of a reader class arrives at max(fluid finish of b blocks over the port phases, the
//   DEPTH-in-flight latency line); forward rounds (P >= 2) per round; activation chunk ci of a group at A0 + ci lam,
//   lam the slowest of its multicast, its shared resource, the senders' landing, the sender loop and the ring credits.
//   A member's compute end is max_j (arrival X_j + the compute of windows j..last), evaluated at the step points of the
//   arrival lines, plus the ring-slot loop. The loops in closed() run over reader classes, forward rounds, groups and
//   candidate windows: no per-request or per-cycle simulation. Debug hook BANDS_SIM=1 restores the per-block
//   recurrences (weight_block, forward, ring_iter / res_iter, mc_send, the compute loop) as the offline reference.
//
// - Tails: K-split partial exchange, the epilogue (pack / copy-out / bias / activation), the write phase (DRAM: busiest
//   link or door of the writes' routes x the door's per-page time; L1 sharded: per-link queue; L1 interleaved:
//   aggregate cap), each member's own write issue, the write barrier. end = max over members.
//
// Max vs sum: every arrival is a max over the mechanisms that can gate it (a stream is as slow as its slowest
// resource); serial work on one RISC or one compute thread is summed (issue + landing + pre + multicast on the sender,
// compute behind the latest arrival, epilogue after compute). Units: times in us (us(c) = c / (f x 1e3)); costs in
// AICLK cycles; channel rates ch_b in GB/s (x 1e3 = B per us). The clock enters through us() and the channel cap
// EP_B_PER_CLK x f; estimate_plan iterates f (clk::solve_clock) on the activity of each pass, lower_bound uses
// clk::fixed_clock (or bisection).

#include "cost_bands.hpp"
#include "cost1d.hpp"  // n_rects
#include "cost2d.hpp"  // rm_tail_cycles (NAT17)
#include "cost_bands_internal.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "clock.hpp"
#include "../amm_debug.hpp"
#include <set>
#include <functional>

namespace ttnn::experimental::prim::automatmul::cost {

// TINY16 (DESIGN.md 2.97 TINY16, C::spill_pack_win): the spill window's pack overlapped with the next subblock's math,
// in the cross re-price on th-row tiles only (not in the BANDS walk's head scope; off with TINY_PAIR=0); hook BANDS_PO=0
bool C::pack_overlap(uint32_t th) {
    return !hw::bands_head_scope() && hw::bands_xreprice(th) && hw::tiny_pair_on() && debug::get_or("BANDS_PO", "1") != "0";
}



namespace {
// NAT14 (DESIGN.md 2.79): a tiny-tile (th 8 / 16) compute's TDP activity, as cost2d's kernel_busy: its cycles x
// clk::duty_k at the FPU duty d = MVMUL cycles (hw::mvmul_pair_cycles: 8 x phases per pair) / those cycles. A tiny pair
// runs ~24 cycles at HiFi2 (TINY2, QB2 292943) of which 16 are MVMULs: counting every cycle at the contour kernel's
// duty over-stated the activity and solved the clock low. 32-row tiles: the cycles as before.
// TINY4 (DESIGN.md 2.78 (b)): at the th-row pair's own measured power per busy cycle (clk::duty_k_th: by its FPU duty
// and subblock class), not the 32-row table extrapolated below its lowest duty. sub: clk::sub_class of the compute's
// subblock (bands_subblock).
double tiny_busy(const WeightLayout& w, uint32_t th, double cyc, double pairs, int sub) {
    if (th >= 32 || cyc <= 0.0 || !hw::tiny_pair_on()) {  // (TINY10 hook TINY_PAIR=0: every cycle at duty_k, as before)
        return cyc;
    }
    const double d = pairs * double(hw::mvmul_pair_cycles(th, w.fidelity)) / cyc;
    return cyc * clk::duty_k_bands(dtype_name(w), fid_name(w.fidelity), d, th, sub);  // (TINY11: the BANDS loop's own)
}
// The compute's subblock of a member m_r x wd (DESIGN §2.3 Subblock): with spill sbw = the largest divisor of the width
// <= 8, sbh <= sbw with sbh x sbw <= 8 (8 tiles = the full-sync fp32 Dst); without spill one subblock covers it
std::pair<uint32_t, uint32_t> bands_subblock(uint32_t m_r, uint32_t wd, bool spill) {
    if (!spill) {
        return {m_r, wd};
    }
    uint32_t sbw = 1, sbh = 1;
    for (auto d : hw::divisors(wd)) {
        if (d <= 8) {
            sbw = std::max(sbw, d);
        }
    }
    for (auto d : hw::divisors(m_r)) {
        if (d * sbw <= 8 && d <= sbw) {
            sbh = std::max(sbh, d);
        }
    }
    return {sbh, sbw};
}
int bands_sub_class(uint32_t m_r, uint32_t wd, bool spill) {
    const auto [h, w] = bands_subblock(m_r, wd, spill);
    return clk::sub_class(h, w);
}

using namespace detail_api;
using opt = std::optional<double>;
constexpr double INF = std::numeric_limits<double>::infinity();



int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// BSM2 out_banks: each output-writing member's DRAM pages as astream_out.cpp writes them -> [(member, [(bank, bytes)])]
// (insertion orders as the Python dicts)
std::vector<std::pair<Core, std::vector<std::pair<uint32_t, double>>>> out_banks(
    const WeightLayout& w, const CostEpi& epi, const Plan& pl) {
    const bool pair = hw::is_pair(epi.act);
    const uint32_t th = pl.th;
    // Output page bytes per tile row: th rows x 32 columns x 2 B (x out_scale for the dtype); a SwiGLU pair writes half
    // the columns at twice the bytes; ROWS_HALF (16-row tiles in 32-row pages) writes full pages of which half is
    // zeros.
    const bool half32 = epi.half32 && th == 16;
    double obytes = double(th * 64) * hw::out_scale(epi.act, epi.odt) * (pair ? 2 : 1);
    if (half32) {
        obytes = double(2 * th * 64) * hw::out_scale(epi.act, epi.odt);
    }
    const int64_t Nt_out = pair ? w.Nt / 2 : w.Nt;
    const int64_t perm = w.out_perm;
    std::vector<std::pair<Core, std::vector<std::pair<uint32_t, double>>>> out;
    for (const auto& m : pl.member_order) {
        const auto [gidx, bi] = pl.member_of.at(m);
        if (pl.ks > 1 && bi > 0) {
            continue;
        }
        const int64_t mv = pl.ks == 1 ? std::min<int64_t>(pl.m_r, int64_t(pl.sh.Mt) - int64_t(bi) * pl.m_r) : pl.m_r;
        const int64_t mt0 = pl.ks == 1 ? int64_t(bi) * pl.m_r : 0;
        const int64_t c0 = pl.lay.groups[gidx].strip.c0, wd = pl.member_w.at(m);
        const int64_t oc0 = pair ? (c0 >> 1) : c0, ow = pair ? (wd >> 1) : wd;
        std::vector<std::pair<uint32_t, double>> d;
        for (int64_t r = 0; r < mv; ++r) {
            for (int64_t n = 0; n < ow; ++n) {
                int64_t col = oc0 + n;
                if (col >= Nt_out) {
                    continue;
                }
                if (perm) {
                    // AMM_OUT_PERM_WB: astream_out's permuted page order (DESIGN §2.18 BSM2)
                    col = ((col % perm) << 3) + col / perm;
                }
                const int64_t u = mt0 + r;
                const int64_t page = (half32 ? (u >> 1) : u) * Nt_out + col;
                // interleaved DRAM pages: page p in bank p mod 8
                const uint32_t b = uint32_t(page % 8);
                auto it = std::find_if(d.begin(), d.end(), [&](const auto& e) { return e.first == b; });
                if (it == d.end()) {
                    d.emplace_back(b, 0 + obytes);
                } else {
                    it->second += obytes;
                }
            }
        }
        out.emplace_back(m, d);
    }
    return out;
}

// BSM2 write_links: every noc_a link of the route from the member to its page's bank door, and the door (an eject
// pseudo-link here) -> bytes. P8: only the busiest resource's bytes are read (the write phase's bound), and they do not
// depend on the clock: summed once per plan on dense per-link arrays (a route is one run of x hops and one run of y
// hops). Byte counts are whole numbers, so the sums are the same in any order; cached in the plan
double write_load_max(const WeightLayout& w, const CostEpi& epi, Plan& pl, const Geometry& die) {
    if (pl.wr_mx) {
        return *pl.wr_mx;
    }
    const int noc = pl.noc_a;
    constexpr int GX = noc::GX, GY = noc::GY;
    std::vector<double> hop(size_t(GX * GY * 2), 0.0), door(size_t(GX * GY), 0.0);
    auto pm = [](int a, int m) { return ((a % m) + m) % m; };
    for (const auto& [m, banks] : out_banks(w, epi, pl)) {
        const XY src = die.ph(m);
        for (const auto& [b, nbytes] : banks) {
            const XY dd = noc == 0 ? noc::EP_NOC0[b] : noc::EP_NOC1[b];
            int x = src.first, y = src.second;
            if (noc == 0) {
                for (; x != dd.first; x = pm(x + 1, GX)) {
                    hop[size_t((x * GY + y) * 2)] += nbytes;
                }
                for (; y != dd.second; y = pm(y + 1, GY)) {
                    hop[size_t((x * GY + y) * 2 + 1)] += nbytes;
                }
            } else {
                for (; y != dd.second; y = pm(y - 1, GY)) {
                    hop[size_t((x * GY + y) * 2 + 1)] += nbytes;
                }
                for (; x != dd.first; x = pm(x - 1, GX)) {
                    hop[size_t((x * GY + y) * 2)] += nbytes;
                }
            }
            // NoC0 routes x first then y (east, south), NoC1 y first then x (north, west): dimension-order routing on
            // the 17 x 12 torus (DESIGN §1.3). The door is counted as a pseudo-link: its bytes are ingested one page
            // per door write time.
            door[size_t(dd.first * GY + dd.second)] += nbytes;
        }
    }
    double mx = 0.0;
    for (const double v : hop) {
        mx = v > mx ? v : mx;
    }
    for (const double v : door) {
        mx = v > mx ? v : mx;
    }
    pl.wr_mx = mx;
    return mx;
}

// ISR-5 out_l1_links: an L1-sharded output's writes on NoC0 (l1s_astream.cpp AMM_OUT_NOCW / swap) -> member ->
// {link (inject and eject included) of the NoC0 route to the shard core of each output tile it writes: bytes}; cached
const std::map<Core, std::map<noc::Link, double>>& out_l1_links(
    const WeightLayout& w, const CostEpi& epi, Plan& pl, const Geometry& die) {
    if (pl.ol_links) {
        return *pl.ol_links;
    }
    const auto& og = *pl.out_geo;
    const bool pair = hw::is_pair(epi.act);
    const double out_tb = double(pl.th * 64) * hw::out_scale(epi.act, epi.odt);
    const uint32_t perm = w.out_perm;
    std::map<Core, std::map<noc::Link, double>> ol;
    for (const auto& [m, gb] : pl.member_of) {
        const auto& [gi, bi] = gb;
        if (pl.ks > 1 && bi > 0) {
            continue;
        }
        const uint32_t mt0 = pl.ks > 1 ? 0 : bi * pl.m_r;
        const uint32_t mv = pl.ks > 1 ? pl.m_r : std::min<uint32_t>(pl.m_r, pl.sh.Mt - bi * pl.m_r);
        const XY src = die.ph(m);
        auto& cnt = ol[m];
        const uint32_t c0 = pl.lay.groups[gi].strip.c0;
        for (uint32_t n = c0; n < c0 + pl.member_w.at(m); ++n) {
            if (n >= w.Nt) {
                continue;
            }
            // ISR-5 (DESIGN §2.25 "ISR-5 decision"): every output tile to its shard core on NoC0, each link of the
            // route charged its bytes
            const uint32_t oc = pair ? n / 2 : (perm ? (n % perm) * 8 + n / perm : n);
            for (uint32_t r = mt0; r < mt0 + mv; ++r) {
                const XY d = die.ph(og.cores.at((r / og.mh) * og.ncol + oc / og.kw));
                for (const auto& l : noc::route(0, src, d)) {
                    cnt[l] += out_tb;
                }
            }
        }
    }
    pl.ol_links = std::move(ol);
    return *pl.ol_links;
}

// FIT2b (DESIGN.md 2.48): an L1 input's activation pages, astream_out's landing interval per page (AICLK cycles) for
// each sender, in place of C_PAGE_L1 / C_PAGE_L1_8 (77 / 73, a fitted landing from dm_read's 70-cycle probe loop). Each
// page is one response of flits(act_tb) flits from the L1 of the core that holds it, the pages interleaved over the
// die's cores (taken uniform: page p's core is the allocator's bank p, a shuffled map the planner does not read), on
// the activation NoC's route source -> sender (its injection, hops and ejection). Every sender of the plan streams at
// once; on a link the expected number of the OTHER senders' page flows is c_l - own_l (c_l: each sender's flows
// through l, 1 / N per source core). A page shares its busiest link per packet round robin, so its interval is
// flits x (1 + E_d[max_{l in route(d, s)} (c_l - own_l)]): 33 cycles (2 KB) for a lone reader, as N3's probe P8 measured
// (33.3, astream_out's own L1 page loop). Derived: noc::flits (ISA packet = header + data flits), dimension-order routes
// (ISA RoutingPaths), one flit per cycle per link (LINK_B); no fitted constant.
// a dimension-order route's links as dense indices (injection, hops, ejection; noc::route's links, no allocation)
template <class F>
void route_ix(int noc, XY s, XY d, F&& fn) {
    constexpr int GX = noc::GX, GY = noc::GY;
    auto pm = [](int a, int m) { return ((a % m) + m) % m; };
    auto ix = [&](int kind, int dim, int x, int y) { return size_t(((kind * 2 + dim) * GX + x) * GY + y); };
    fn(ix(1, 0, s.first, s.second));
    int x = s.first, y = s.second;
    if (noc == 0) {
        for (; x != d.first; x = pm(x + 1, GX)) {
            fn(ix(0, 0, x, y));
        }
        for (; y != d.second; y = pm(y + 1, GY)) {
            fn(ix(0, 1, x, y));
        }
    } else {
        for (; y != d.second; y = pm(y - 1, GY)) {
            fn(ix(0, 1, x, y));
        }
        for (; x != d.first; x = pm(x - 1, GX)) {
            fn(ix(0, 0, x, y));
        }
    }
    fn(ix(2, 0, d.first, d.second));
}
constexpr size_t RIX_N = size_t(6 * noc::GX * noc::GY);

std::map<Core, double> l1_page_calc(const Geometry& die, const Plan& pl) {
    const int noc_a = pl.noc_a;
    std::vector<Core> snd;
    for (const auto& g : pl.agroups) {
        for (const auto& s : g.senders) {
            if (std::find(snd.begin(), snd.end(), s) == snd.end()) {
                snd.push_back(s);
            }
        }
    }
    const double inv = 1.0 / double(std::max<size_t>(1, die.phys_order.size()));
    std::vector<double> c(RIX_N, 0.0);
    for (const auto& sc : snd) {
        const XY s = die.ph(sc);
        for (const auto& [cd, d] : die.phys_order) {
            if (d != s) {
                route_ix(noc_a, d, s, [&](size_t k) { c[k] += inv; });
            }
        }
    }
    const double fl = double(noc::flits(double(pl.act_tb)));
    std::map<Core, double> out;
    std::vector<double> own(RIX_N);
    for (const auto& sc : snd) {
        const XY s = die.ph(sc);
        std::fill(own.begin(), own.end(), 0.0);
        for (const auto& [cd, d] : die.phys_order) {
            if (d != s) {
                route_ix(noc_a, d, s, [&](size_t k) { own[k] += inv; });
            }
        }
        double e = 0.0;
        for (const auto& [cd, d] : die.phys_order) {
            if (d != s) {
                double m = 0.0;
                route_ix(noc_a, d, s, [&](size_t k) { m = std::max(m, c[k] - own[k]); });
                e += m * inv;
            }
        }
        out[sc] = fl * (1.0 + e);
    }
    return out;
}
// (cached in the plan: clock-independent)
const std::map<Core, double>& l1_page_cyc(const Geometry& die, Plan& pl) {
    if (!pl.l1pg) {
        pl.l1pg = l1_page_calc(die, pl);
    }
    return *pl.l1pg;
}

// FIT2b (DESIGN.md 2.48): the ring credits' completion after the first credit issue, in place of C_CRED_RET 266 (the
// intercept left after 10.3 x nrecv in W10's zones, MEAS_dm s18.2): the farthest member's credit atomic, its issue
// (noc::C_ATOM_ISS, counted) and its one-way trip to the owner (noc::lat_oneway over its hops on the activation NoC);
// the owner-serialised increments (C_CRED_RECV x nrecv) stay with the caller
double cred_ret_cyc(const Geometry& die, int noc, const AGroup& g) {
    double h = 0.0;
    const XY o = die.ph(g.senders[0]);
    for (const auto& m : g.members) {
        h = std::max(h, double(noc::hops(noc, die.ph(m), o)));
    }
    return noc::C_ATOM_ISS + noc::lat_oneway(h);
}

// PLAN2 (DESIGN.md 2.118): the forward rounds' routes (reader core -> its NoC0 links to its partners, partner count), in
// pl.readers order, and per route and link (set order) the other routes holding that link (routes order): clock-free,
// built once per plan (the closed form's link loads looked every link up in every route, per round and clock iteration)
}  // namespace
struct FwdPre {
    std::vector<std::pair<Core, std::pair<std::set<std::pair<XY, XY>>, uint32_t>>> froutes;
    std::vector<std::vector<std::vector<uint32_t>>> cross;
};
namespace {

struct RState {
    const Reader* r = nullptr;
    double rate = 0;
    std::optional<std::vector<std::pair<double, double>>> ph;
    std::vector<opt> issue, done;
    double fwd_end = 0;
    opt fwd_flush, fwd_start;
    double L1st = 0, H0 = 0;
    std::optional<double> L1st0;  // GLX WLAT_START: the first fill's door wait at u = 1
    std::map<uint32_t, double> fwd_end_c;
};

struct SndState {  // a sender's state in ring_iter / res_iter
    double t = 0, left = 0, land = 0, mc_end = 0;
    uint32_t nxt = 0;
    std::map<uint32_t, double> iss;
    Core snd;
};

struct GState {
    const AGroup* g = nullptr;
    std::vector<Core> sim_members;
    std::map<Core, double> snd_mc_end;
    std::vector<opt> chunk_arr;
    std::map<Core, std::vector<double>> H;
    // ring / resident sender loops
    bool ring_init = false, res_init = false;
    std::vector<SndState> x;  // senders in order
    opt left;
    std::vector<Core> plain;
};

struct PgWin {
    double a, b, n;
};

struct Sim {
    const WeightLayout& w;
    const CostEpi& epi;
    Plan& pl;
    const Geometry& die;
    double f, fk;
    uint32_t NB, kb, m_r, th, Ga, nchunk, Da, KCB, ks, act_tb;
    bool spill;
    std::array<double, 8> ch_b{}, bank_eff{};
    std::map<uint32_t, double> ub;
    std::map<uint32_t, int> nrd_bank;
    std::map<uint32_t, double> pcs_bank;  // ISR: the request each reader of a bank has queued at its door
    std::vector<RState> rstate;  // one per class (representatives)
    std::map<Core, Core> rep_of;
    std::map<Core, int> mult;
    std::vector<Core> all_members, members;
    std::map<Core, std::vector<opt>> w_av, pop;
    std::map<Core, double> comp_end;
    std::map<Core, size_t> reader_of;  // core -> index into rstate
    std::map<Core, int> member_grp;
    std::vector<GState> groups;
    MSet mset;
    std::map<int, double> res_free;
    std::map<int, std::vector<std::pair<double, double>>> mc_runs;
    std::map<int, std::set<int>> xcg;
    std::map<Core, std::vector<PgWin>> pg_win;
    double lat = 0, cpg = 0;
    std::map<Core, double> l1pg;  // FIT2b: L1 input's page landing interval per sender (l1_page_cyc)
    std::optional<uint32_t> ring_c;
    uint32_t kt8 = 0, kr = 0;
    std::map<Core, std::array<double, 3>> pg_terms;
    std::map<std::pair<bool, double>, std::map<Core, std::array<double, 3>>> pg_terms_x;  // PLN2: page_terms_at
    double mc_bytes = 0;
    double busy = 0;
    double tiny_cyc = 0, tiny_kcyc = 0, tiny_mv = 0;  // TINY11: reported only (Detail)

    Sim(const WeightLayout& w_, const CostEpi& e_, Plan& pl_, double f_) :
        w(w_), epi(e_), pl(pl_), die(geometry_ref(w_)), f(f_), fk(f_ * 1e3) {}

    double us(double cyc) const { return cyc / fk; }
    // FIT2b: an L1 input page's landing interval at sender s (cycles): its busiest shared link (l1_page_cyc) or its
    // ejection port left over by the sender's own weight landing (page_terms), the later
    double l1_cl(const Core& s) { return std::max(page_terms(s)[0], l1pg.at(s)); }
    // FIT2b (DESIGN.md 2.48): a forwarding reader's one-in-flight read of one block after its forward (FWD_SERIAL), in
    // place of C_RD1_16K (811 per 16 KB, MEAS_dm s9B's in-situ read phase): the lone read's round trip to its bank's
    // door (noc::lat_read: wstream's issue, the NIUs, the hops both ways, the L1 and DRAM service, the flits) with the
    // response streaming at the bank's channel rate where that is slower than the link (blk / chb > flits). Its bank
    // queue is not added: in FWD_SERIAL's regime the bank's other readers are forwarding, not reading (MEAS_dm s10.11)
    // FIT2b (DESIGN.md 2.48): the forwarding reader's RISC time for one partner's copy of nbytes, in place of FWD_CYC_16K
    // (370 per 16 KB, MEAS_dm s9B's in-situ write phase over (P - 1)): each 16 KB packet's issue at the poll floor
    // (C_ISS_FLOOR; the command buffer takes the next packet once this one has left) and its flits on the link
    // (noc::flits) + UC_FIX, then the valid word (one flit + UC_FIX). fwd_ack_cyc: the round's write barrier, the last
    // write's acknowledgement round trip to the farthest partner (two one-way trips + the target's L1 service).
    // s9B write phases P = 2 / 3 / 4: 392 / 724 / 1056 derived vs 472 / 744 / 1117-1223 measured (C_RD1 + FWD: the
    // 811 / 370 composites they replace gave 383 / 766 / 1149)
    static double fwd_cyc(double nbytes) {
        const double npk = std::max(1.0, std::ceil(nbytes / C::PKT));
        return npk * (noc::C_ISS_FLOOR + C::UC_FIX) + double(noc::flits(nbytes)) + 1 + C::UC_FIX;
    }
    double fwd_ack_cyc(const Reader& r) const {
        double h = 0.0;
        for (const auto& p : r.partners) {
            h = std::max(h, double(noc::hops(pl.noc_w, die.ph(r.core), die.ph(p))));
        }
        return 2.0 * noc::lat_oneway(h) + noc::T_SVC_L1;
    }
    // FIT2b: the K-split partial exchange's data rate under the weight readers' responses (xch_cycles' share_bclk): on
    // each link of its route (member -> band 0's core on noc_a) it keeps what the readers' response flows (door -> reader
    // on noc_w, each at its stream rate) leave of the link's EP_B_PER_CLK, and no less than one round-robin turn among
    // the link's flows; the busiest link binds. Flows on the other NoC share no link (the idle rate)
    std::optional<std::map<noc::Link, std::pair<double, int>>> rd_load;
    double xch_share(const Core& m, const Core& dst) {
        if (!rd_load) {
            rd_load.emplace();
            const auto& ep = pl.noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
            for (const auto& st : rstate) {
                for (const auto& l : noc::route(pl.noc_w, ep[st.r->bank], die.ph(st.r->core))) {
                    auto& v = (*rd_load)[l];
                    v.first += st.rate / fk;
                    v.second += 1;
                }
            }
        }
        double sh = C::EP_B_PER_CLK;
        for (const auto& l : noc::route(pl.noc_a, die.ph(m), die.ph(dst))) {
            if (auto it = rd_load->find(l); it != rd_load->end()) {
                const auto [ld, n] = it->second;
                sh = std::min(sh, std::max(C::EP_B_PER_CLK - ld, C::EP_B_PER_CLK / double(n + 1)));
            }
        }
        return sh;
    }
    // FIT2b (DESIGN.md 2.48): stacked 'split' groups whose routes cross (mc_resources' soft pairs), in place of
    // MC_RR_SPLIT_K 1.17. Per-packet stamps of MEAS_dm s10.5's case (exabox 290775, dm_mclpk.cpp): the two senders
    // settle in anti-phase, each one's first run overlapping the other's second; the crossing linked run holds its
    // path, so the overlapped run issues two packets (the command buffer's depth: the second returns at +60) and then
    // waits for the crossing run to finish; the crossing run is not slowed. Per chunk a group stalls for the crossing
    // run's link time (npk packets of PKT / 64 flits + MC_LINK_FIX + MC_LINK_DEST D each, NOC-21) less its own two
    // packets, spread over its soft runs' linked cost: kf = 1 + stall / sum cy. The case: 1140 - 570 = 570 over
    // 2 x 1589 -> x 1.18 (measured 3477 / 2981 = 1.17, B east-first 1.20)
    void soft_kf(const McRes& res) {
        const int64_t nbytes = int64_t(std::min(Ga, NB)) * m_r * kb * act_tb;
        const double npk = double(std::max<int64_t>(1, ceil_div(nbytes, C::PKT)));
        auto cpk = [](double D) { return C::PKT / 64.0 + C::MC_LINK_FIX + C::MC_LINK_DEST * D; };
        std::map<int, double> hold, own, cys;  // per group: its longest soft run's link time, its own packet, sum cy
        for (const auto& [gi, ri] : res.soft) {
            const auto& gs = groups[size_t(gi)];
            const auto& rect = gs.g->rects[size_t(ri)];
            const double D = double(rect.cores.size());
            hold[gi] = std::max(hold[gi], npk * cpk(D));
            own[gi] = std::max(own[gi], cpk(D));
            cys[gi] += C::mc_linked_cyc(nbytes, gs.H.at(gs.g->senders[0])[size_t(ri)], D);
        }
        for (const auto& [gi, ri] : res.soft) {
            double st = 0.0;
            if (auto it = res.soft_x.find(gi); it != res.soft_x.end()) {
                for (int gj : it->second) {
                    st = std::max(st, hold[gj] - 2.0 * own[gi]);
                }
            }
            mset.rk[{gi, ri}].second = 1.0 + st / cys[gi];
        }
    }
    double rd1_us(const Reader& r) const {
        const auto& ep = (pl.noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1)[r.bank];
        const double b = double(r.blk);
        const double chb = ch_b[r.bank] * 1e3 / fk;
        const double cyc = noc::lat_read(pl.noc_w, die.ph(r.core), ep, b, true, noc::c_iss("wstream")) +
                           std::max(0.0, b / chb - double(noc::flits(b)));
        return us(cyc);
    }

    opt popt(const Core& core, int64_t j) {
        if (j < 0) {
            return 0.0;
        }
        const int64_t idx = j * Ga + std::min<int64_t>(Ga, int64_t(NB) - j * Ga) - 1;
        return pop.at(rep_of.at(core))[idx];
    }

    // WLAT_NOC (DESIGN §2.18 N2): a weight block's first response = noc::lat_read (reader -> its bank's door on noc_w,
    // DRAM service, the piece's flits; issue c_iss("wstream")) + the door wait behind the bank's other readers: (k - 1)
    // requests' occupancy (REQ_A_RD on NoC0, req_a_rd1 on NoC1: FIT2b) and their queued pieces at the channel rate, times the
    // bank's busy fraction u (from the previous clock iteration's end; 1 on the first pass and, with WLAT_START, for
    // the first fill). ISR: each other reader's queued request is its own piece, not a 16 KB packet (DESIGN §2.25).
    double l_first(const Reader& r, bool start = false) {
        const auto& ep = (pl.noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1)[r.bank];
        const double pc = std::min(r.piece, double(r.blk));
        const double l = noc::lat_read(pl.noc_w, die.ph(r.core), ep, pc, true, noc::c_iss("wstream"));
        const double chb = ch_b[r.bank] * 1e3 / fk;
        auto it = ub.find(r.bank);
        const double u = start ? 1.0 : (it != ub.end() ? it->second : 1.0);  // GLX WLAT_START: launch burst
        // ISR: each other reader's queued request is its own piece (a strip row when row-strided), not a 16 KB packet
        const double ra = pl.noc_w == 0 ? C::REQ_A_RD : C::req_a_rd1(pc, chb);  // FIT2b: NoC1 at the door floor
        const double wait = u * (double(nrd_bank[r.bank] - 1) * ra + (pcs_bank[r.bank] - pc) / chb);
        return us(l + wait);
    }

    // PAGE_NOC (DESIGN §2.18 N3; R1 adds the third term): activation sender s's DRAM page reads -> {landing interval
    // per page (cycles), first page's response (us), the read barrier's extra wait for the last pages (us)}. Issue
    // (C_PG_ISSUE + C_ROW_ISSUE) is priced apart.
    // - landing: each page's flits through the sender's ejection port (64 B/clk, shared with its own weight landing
    // when noc_a == noc_w), and no faster than the slowest bank's time per page / 8 (pages interleave over 8 banks that
    // serve in parallel).
    // - a bank's time per page: on the weight door (noc_a == noc_w) the door serves its readers in turn, so a page
    // waits one piece of every other reader (N3 probe P7: 150 cycles / page with 4 readers); on the other door the two
    // doors share the channel finely, the page streams at half the channel while the weight door streams. Both weighted
    // by the busy fraction u.
    // - first page: noc::lat_read + the same wait, or on the other door half a weight piece (P7: +233 cycles measured,
    // half a 16 KB piece = 174; the rest open).
    // astream_out's DRAM requests per activation row and K block: KT8 runs of up to kr tiles (one request each), else
    // one per tile; KRN RD1_SPLIT with the activation on NoC1: each request in rd1_pieces(bytes) <= 1 KiB commands
    // (RD1_WS: the stateful split's further pieces at RD1_WS cycles each, in full requests of cpg)
    double act_reqs_row(uint32_t kt8_, uint32_t kr_) const {
        if (pl.in_l1) {
            // R2D5 (DESIGN.md 2.66): GATHER (l1s_astream.cpp IN_MODE 2, KT8 = 0) reads each shard row's run of a
            // block's kb tiles with one request (read_run): per block, the shards [k0, k0 + kb) spans (k0 = b kb), the
            // mean over the NB blocks
            if (pl.g_ikw && !kt8_) {
                double runs = 0.0;
                for (uint32_t b = 0; b < NB; ++b) {
                    const uint32_t k0 = b * kb;
                    runs += double((k0 + kb - 1) / pl.g_ikw - k0 / pl.g_ikw + 1);
                }
                return runs / double(std::max<uint32_t>(1, NB));
            }
            return double(kb);
        }
        const bool split = rd1_split() && pl.noc_a == 1;
        if (kt8_) {
            const double runs = double(ceil_div(kb, kr_));
            return split ? runs * rd1_iss(double(rd1_pieces(double(std::min<uint32_t>(kb, kr_)) * act_tb)), cpg) : runs;
        }
        return double(kb) * (split ? rd1_iss(double(rd1_pieces(double(act_tb))), cpg) : 1.0);
    }
    // PLN2 (DESIGN.md 2.54, PLN-2): page_terms of a DRAM page of pgb bytes (l1 false) for any page kind: the bias read
    // of an L1-input program (GATHER) is a DRAM read though its activation is not
    std::array<double, 3> page_terms(const Core& s) { return page_terms_at(s, pl.in_l1, double(act_tb)); }
    std::array<double, 3> page_terms_at(const Core& s, bool l1, double pgb) {
        auto& memo = (l1 == pl.in_l1 && pgb == double(act_tb)) ? pg_terms : pg_terms_x[std::make_pair(l1, pgb)];
        auto it = memo.find(s);
        if (it != memo.end()) {
            return it->second;
        }
        const int noc = pl.noc_a;
        const XY src = die.ph(s);
        // KRN RD1_SPLIT: a DRAM page on NoC1 lands as rd1_pieces(pgb) responses (a header flit each), and holds its
        // channel at the smaller request's efficiency
        const bool sp1 = rd1_split() && noc == 1 && !l1 && pgb > RD1_MAX;
        const double flit = sp1 ? double(rd1_pieces(pgb)) * double(noc::flits(RD1_MAX)) : double(noc::flits(pgb));
        const double effp = sp1 ? req_eff(RD1_MAX) / req_eff(pgb) : 1.0;
        double own = 0.0;
        if (noc == pl.noc_w) {
            auto ri = reader_of.find(s);
            if (ri != reader_of.end()) {
                // the sender's own weight landing on the same NoC, B per cycle. The 0.9 cap keeps the port share below
                // 1 (finite ej): PROVENANCE UNKNOWN (no recorded source; a numeric guard).
                own = std::min(rstate[ri->second].rate / fk, C::EP_B_PER_CLK * 0.9);
            }
        }
        // ejection: the page's flits at the port's rate left over by the own weight landing
        const double ej = flit * C::EP_B_PER_CLK / (C::EP_B_PER_CLK - own);
        // L1 input: pages from every core's L1 bank: the mean lone read over the die's cores (no channel)
        if (l1) {
            double sum = 0;
            for (const auto& [c, d] : die.phys_order) {
                sum += noc::lat_read(noc, src, d, pgb, false, cpg);
            }
            const std::array<double, 3> r{ej, us(sum / double(die.phys_order.size())), 0.0};
            memo[s] = r;
            return r;
        }
        const auto& doors = noc == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
        std::vector<double> tb, lats;
        for (uint32_t b = 0; b < 8; ++b) {
            const double chb = ch_b[b] * 1e3 / fk;
            auto ui = ub.find(b);
            const double u = ui != ub.end() ? ui->second : 1.0;
            std::vector<double> pcs;
            for (const auto& r : pl.readers) {
                if (r.bank == b) {
                    pcs.push_back(std::min(r.piece, double(r.blk)));
                }
            }
            double wait, first;
            if (noc == pl.noc_w) {
                double sp = 0;
                for (double p : pcs) {
                    sp += p;
                }
                wait = u * sp / chb;
                // same door: one response of every other reader ahead of the page
                first = wait;
            } else {
                // other door: the channel shared finely; the first page waits half the piece in service (P7)
                wait = pcs.empty() ? 0.0 : u * pgb / chb;
                first = pcs.empty() ? 0.0 : u * *std::max_element(pcs.begin(), pcs.end()) / 2 / chb;
            }
            tb.push_back(pgb / (chb * effp) + wait);
            lats.push_back(noc::lat_read(noc, src, doors[b], pgb, true, cpg) + first);
        }
        double xmax = 0.0;
        // R1 (DESIGN §2.18 R1, PAGE_MAXRES): the chunk's read barrier waits for its LAST page of each bank (the issue
        // walks the banks cpg apart), each behind a uniform residual on [0, T_b] of the weight response its bank
        // streams (T_b = u_b x (occupancy + piece / channel rate); a piece, or one block when the ring has D <= DEPTH
        // slots). Extra wait = E[max_k (R_k - k cpg)] - mean(T_b) / 2 (the mean is already in `first`). E[max] =
        // integral of (1 - F), F(x) = prod_k clip((x + k cpg) / T_k, 0, 1), the longest residuals issued last; n_ = 200
        // is the midpoint rule's resolution (numerical, not a device constant). Measured: R1 job a (p03t08) k16k M=32
        // P1c1k1, issue end -> barrier end 1194 cycles vs lone read 520 + mean residual 174.
        if (noc != pl.noc_w) {  // PAGE_MAXRES
            std::vector<double> Tb;
            for (uint32_t b = 0; b < 8; ++b) {
                std::vector<double> pcs;
                for (const auto& r : pl.readers) {
                    if (r.bank == b) {
                        pcs.push_back((r.D >= r.nb || r.D > C::DEPTH) ? r.piece : std::min(r.piece, double(r.blk)));
                    }
                }
                if (!pcs.empty()) {
                    auto ui = ub.find(b);
                    const double u = ui != ub.end() ? ui->second : 1.0;
                    const double pmx = *std::max_element(pcs.begin(), pcs.end()), chb_ = ch_b[b] * 1e3 / fk;
                    Tb.push_back(u * ((pl.noc_w == 0 ? C::REQ_A_RD : C::req_a_rd1(pmx, chb_)) + pmx / chb_));
                }
            }
            if (!Tb.empty()) {
                std::stable_sort(Tb.begin(), Tb.end());
                const double step = cpg;
                const double hi = Tb.back();
                const double lo = 0.0;
                const int n_ = 200;
                double acc = 0.0;
                for (int i = 0; i < n_; ++i) {
                    const double x = lo + (hi - lo) * (i + 0.5) / n_;
                    double F = 1.0;
                    int k = 0;
                    for (auto itb = Tb.rbegin(); itb != Tb.rend(); ++itb, ++k) {
                        const double T = *itb;
                        F *= T > 0 ? std::min(1.0, std::max(0.0, (x + k * step) / T)) : 1.0;
                    }
                    acc += (1.0 - F);
                }
                const double emax = acc * (hi - lo) / n_;
                double sT = 0;
                for (double v : Tb) {
                    sT += v;
                }
                xmax = std::max(0.0, emax - sT / double(Tb.size()) / 2);
            }
        }
        double mtb = tb[0], sl = 0;
        for (double v : tb) {
            mtb = std::max(mtb, v);
        }
        for (double v : lats) {
            sl += v;
        }
        // landing per page = max(ejection, slowest bank / 8); first page = the mean over the 8 banks
        const std::array<double, 3> r{std::max(ej, mtb / 8), us(sl / 8), us(xmax)};
        memo[s] = r;
        return r;
    }

    // (BANDS_SIM path) Chunk ci's multicast by sender s from t: per rectangle a linked data run + the valid word,
    // rectangles one after another on the sender; each rectangle waits for its multicast resource (res_free) and its
    // starving groups (MC_STARVE). -> (end, the RISC's issue return).
    std::pair<double, double> mc_send(int gi, uint32_t ci, const Core& s, double t) {
        auto& gs = groups[gi];
        const auto& g = *gs.g;
        const uint32_t n = std::min<uint32_t>(Ga, NB - ci * Ga);
        const int64_t nbytes = int64_t(n) * m_r * kb * act_tb;
        // MEAS_dm s10.5: two conflicting far-corner linked streams do not alternate; the later group's chunk c waits
        // for the earlier group's chunk c + its ring depth in chunks (the end of its stream when resident). Measured,
        // DESIGN §2.3, §2.18.
        {  // MC_STARVE
            const uint32_t ahead = ring_c.has_value() ? *ring_c : nchunk;
            for (int ri = 0; ri < int(g.rects.size()); ++ri) {
                auto hi = mset.hp.find({gi, ri});
                if (hi == mset.hp.end()) {
                    continue;
                }
                for (int hg : hi->second) {
                    t = std::max(t, act_chunk(hg, std::min<uint32_t>(ci + ahead, nchunk - 1)));
                }
            }
        }
        const double k_same = g.S > 1 ? C::MC_SAME_RECT_K : 1.0;
        opt riss;
        for (int ri = 0; ri < int(g.rects.size()); ++ri) {
            const auto& rect = g.rects[ri];
            if (rect.cores.size() == 1 && rect.cores[0] == s) {
                continue;
            }
            const double Hh = gs.H.at(s)[ri];
            const double D = double(rect.cores.size());
            const int64_t npk = std::max<int64_t>(1, ceil_div(nbytes, C::PKT));
            const auto [rk, kf] = mset.rk.at({gi, ri});
            auto rf = res_free.find(rk);
            const double t0_ = std::max(t, rf != res_free.end() ? rf->second : 0.0);
            // Linked multicast run (C::mc_linked_cyc: flits, one path reservation of H hops, per further packet, the
            // valid word). Measured: NOC-19, NOC-21. kf: the conflict-set factor (soft crossings: soft_kf /
            // factor 1 for serial conflicts, FIT2b).
            double cy = C::mc_linked_cyc(nbytes, Hh, D);
            if (!riss.has_value()) {
                riss = t0_;
            }
            // FIT2b (DESIGN.md 2.48): the bare linked cost on rings and resident activations alike, as measured in
            // situ (MEAS_dm s18.4, DESIGN §2.3 Ring sender; R1 RES_LINKED); MC_RECV_SLOW's divide-and-multiply removed
            const double xs = 0.0;
            t = t0_ + us(cy * kf * k_same) + xs;
            mc_runs[gi].emplace_back(t0_, t);
            mc_bytes += double(nbytes);
            res_free[rk] = t;
            // N7 MC_RISS_PKT (DESIGN §2.18 N7): the command buffer takes packet k + 1 once packet k has left, so the
            // RISC is held for MC_FIX + MC_HOP H + (npk - 1) x 256 + (npk - 2) MC_LINK_FIX cycles (Measured A_MC
            // 1099-1140 vs 1045-1141 priced)
            if (npk > 1) {  // MC_RISS_PKT
                const double data_ = double(npk - 1) * C::PKT / 64.0;
                *riss += us(C::MC_FIX + C::MC_HOP * Hh + data_ + double(std::max<int64_t>(0, npk - 2)) * C::MC_LINK_FIX) +
                         xs * data_ / (double(nbytes) / 64.0);
            } else {
                *riss += us(double(nbytes) / 64.0 + C::MC_FIX);
            }
        }
        return {t, riss.has_value() ? *riss : t};
    }

    // (BANDS_SIM path) Sender st issues chunk j's pages: rows x requests (KT8 with DRAM input: ceil(kb / kr) requests
    // per row, the bank-major merge, DESIGN §2.3) at cpg each + C_ROW_ISSUE per row; the pages land FIFO behind the
    // previous chunk's at the landing interval, or with the last issue + first response (+ the barrier's residual,
    // PAGE_MAXRES).
    double ring_issue(GState& gs, SndState& st, uint32_t j, double t) {
        const auto& g = *gs.g;
        const uint32_t nj = std::min<uint32_t>(Ga, NB - j * Ga);
        const int64_t rows = int64_t(nj) * g.m_valid;
        const double req = double(rows) * act_reqs_row(kt8, kr);
        const double t1 = t + us(double(req) * cpg + double(rows) * C::C_ROW_ISSUE);
        if (!pl.in_l1) {  // PAGE_NOC
            const auto [cl, lat_, xm] = page_terms(st.snd);
            const double ls = std::max(t + lat_, st.land);
            st.land = std::max(ls + us(double(rows * kb) * cl), t1 + lat_ + xm);
            pg_win[st.snd].push_back({ls, st.land, double(rows * kb)});
        } else {
            const double ls = std::max(t + lat, st.land);
            st.land = std::max(ls + us(double(rows * kb) * l1_cl(st.snd)), t1 + lat);
            pg_win[st.snd].push_back({ls, st.land, double(rows * kb)});
        }
        st.iss[j] = st.land;
        st.nxt = j + g.S;
        return t1;
    }

    // (BANDS_SIM path) astream_out's read-ahead: while fewer than ACT_AHEAD own chunks are in flight, each check costs
    // C_RA_STEP and issues the next chunk if its ring slot is free (the member compute of chunk j - ring_c is done).
    // RING_RA2 (W9, MEAS_dm s17.7): also right after the own multicast.
    double read_ahead(GState& gs, const Core& s, SndState& st, double t, uint32_t ci, bool after_mc) {
        while (st.nxt < nchunk) {
            uint32_t inflight = 0;
            for (const auto& [j, v] : st.iss) {
                if (j > ci || (j == ci && !after_mc)) {
                    ++inflight;
                }
            }
            if (inflight >= C::ACT_AHEAD) {
                break;
            }
            const uint32_t j = st.nxt;
            t += us(C::C_RA_STEP);
            bool ok = true;
            for (uint32_t jj = after_mc ? ci + 1 : ci; jj <= j; ++jj) {
                const opt pt = popt(s, int64_t(jj) - int64_t(*ring_c));
                if (!pt.has_value() || *pt > t) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }
            t = ring_issue(gs, st, j, t);
        }
        return t;
    }

    SndState& sender_state(GState& gs, const Core& s) {
        for (auto& x : gs.x) {
            if (x.snd == s) {
                return x;
            }
        }
        throw std::runtime_error("cost_bands: no sender state");
    }

    // (BANDS_SIM path) W10 ring sender model (MEAS_dm s18, DESIGN §2.3 Ring sender, §2.18 R1): loop top (C_RING_TOP),
    // read-ahead, the owner's barrier on the chunk's landed pages, the members' credit chain (valid word, credit issue,
    // owner atomics, CRED_SEEN), the multicast, RA2.
    void ring_iter(int gi, uint32_t ci) {
        auto& gs = groups[gi];
        const auto& g = *gs.g;
        const uint32_t S = g.S;
        if (!gs.ring_init) {
            gs.ring_init = true;
            for (uint32_t i = 0; i < g.senders.size(); ++i) {
                SndState x;
                x.nxt = i;
                x.snd = g.senders[i];
                gs.x.push_back(x);
            }
            std::set<Core> snd(g.senders.begin(), g.senders.end());
            std::set<Core> plain;
            for (const auto& m : g.members) {
                if (!snd.contains(m)) {
                    plain.insert(rep_of.at(m));
                }
            }
            gs.plain.assign(plain.begin(), plain.end());
        }
        const Core owner = g.senders[ci % S];
        const int64_t rc = *ring_c;
        std::vector<double> cred;
        for (auto& st : gs.x) {
            double t = std::max(st.t + us(C::C_RING_TOP), st.left);
            t = read_ahead(gs, st.snd, st, t, ci, false);
            const opt fr = popt(st.snd, int64_t(ci) - rc);
            t = std::max(t, fr.has_value() ? *fr : 0.0);
            st.t = t;
            if (st.snd != owner) {
                cred.push_back(t);
            }
        }
        const opt lf = gs.left;
        const double v0 = lf.has_value() ? *lf + us(C::C_VALID_FIRST) : 0.0;
        const double v1 = lf.has_value() ? *lf + us(C::C_VALID_LAST) : 0.0;
        std::vector<double> c_first, c_last;
        for (const auto& m : gs.plain) {
            const opt p = popt(m, int64_t(ci) - rc);
            c_first.push_back(std::max(v0 + us(C::C_MEMB_CRED), p.has_value() ? *p : 0.0));
        }
        for (const auto& m : gs.plain) {
            const opt p = popt(m, int64_t(ci) - rc);
            c_last.push_back(std::max(v1 + us(C::C_MEMB_CRED), p.has_value() ? *p : 0.0));
        }
        c_first.insert(c_first.end(), cred.begin(), cred.end());
        c_last.insert(c_last.end(), cred.begin(), cred.end());
        const int64_t nrecv = int64_t(g.members.size()) - 1;
        double done = 0.0;
        if (nrecv > 0) {
            const double mn = *std::min_element(c_first.begin(), c_first.end());
            const double mx = *std::max_element(c_last.begin(), c_last.end());
            // credits complete: the first credit + cred_ret_cyc + C_CRED_RECV per receiver (owner-serialised atomics), or
            // the last credit + C_CRED_RET1
            done = std::max(mn + us(cred_ret_cyc(die, pl.noc_a, g) + C::C_CRED_RECV * double(nrecv)), mx + us(C::C_CRED_RET1));
        }
        auto xi = xcg.find(gi);
        // N7 MC_XCRED (DESIGN §2.18 N7): side groups whose credits cross another group's multicast tree wait out that
        // multicast (its last 3 runs checked)
        if (xi != xcg.end() && !xi->second.empty() && nrecv > 0) {
            const double a0 = *std::min_element(c_first.begin(), c_first.end());
            const double a1 = *std::max_element(c_last.begin(), c_last.end());
            for (int gj : xi->second) {
                const auto& runs = mc_runs[gj];
                for (size_t k = runs.size() > 3 ? runs.size() - 3 : 0; k < runs.size(); ++k) {
                    const auto [ra, rb] = runs[k];
                    if (ra < a1 + us(C::C_CRED_RET1) && rb > a0) {
                        done = std::max(done, rb + us(C::C_CRED_RET1));
                    }
                }
            }
        }
        SndState& st = sender_state(gs, owner);
        double t = st.t;
        if (!st.iss.contains(ci)) {
            t = ring_issue(gs, st, ci, t);
        }
        double land_ci = st.iss.at(ci);
        st.iss.erase(ci);
        // R1 CRED_LAND: the members' credit atomics reach the owner while its pages land and delay the landing by the
        // overlap (DESIGN §2.18 R1)
        if (nrecv > 0 && !pl.in_l1) {  // CRED_LAND
            const double w0 = *std::min_element(c_first.begin(), c_first.end()) + us(cred_ret_cyc(die, pl.noc_a, g));
            const double w1 = w0 + us(C::C_CRED_RECV * double(nrecv));
            std::optional<double> ls_last;
            for (const auto& pw : pg_win[owner]) {
                if (std::abs(pw.b - land_ci) < 1e-9) {
                    ls_last = pw.a;
                }
            }
            const double ls_ = ls_last.has_value() ? *ls_last : land_ci;
            const double ov = std::max(0.0, std::min(w1, land_ci) - std::max(w0, ls_));
            land_ci += std::min(ov, w1 - w0);
        }
        // C_RING_PRE overlaps the landing except its post-barrier part C_RING_POST (credit check, flush, valid set)
        t = std::max(t + us(C::C_RING_PRE - C::C_RING_POST), land_ci) + us(C::C_RING_POST);
        t = std::max(t, done + us(C::C_CRED_SEEN));
        const auto [te, riss] = mc_send(gi, ci, owner, t);
        SndState& st2 = sender_state(gs, owner);  // (mc_send may have run other groups; this group's states stay put)
        st2.left = te;
        gs.left = te;
        // chunk ci in every member: the multicast's end + the valid word's latency
        gs.chunk_arr[ci] = te + noc::at_clock_us(C::L_NOC_US, 0.0, f);
        t = riss;
        t = read_ahead(gs, owner, st2, t, ci, true);  // RING_RA2
        st2.t = t;
        for (auto& o : gs.x) {
            if (o.snd != owner) {
                o.t = std::max(o.t, *gs.chunk_arr[ci]);
            }
        }
    }

    // (BANDS_SIM path) R1 RES_RISC: a resident activation's senders run astream_out's loop per RISC: ACT_AHEAD chunks
    // issued before the first barrier, then barrier (C_RES_PRE / POST), multicast; the other senders wait for each
    // chunk's valid word. DESIGN §2.18 R1.
    void res_iter(int gi, uint32_t ci) {
        auto& gs = groups[gi];
        const auto& g = *gs.g;
        if (!gs.res_init) {
            gs.res_init = true;
            for (uint32_t i = 0; i < g.senders.size(); ++i) {
                SndState x;
                x.nxt = i;
                x.snd = g.senders[i];
                gs.x.push_back(x);
            }
        }
        const Core owner = g.senders[ci % g.S];
        for (auto& st : gs.x) {
            double t = st.t + us(C::C_RING_TOP);
            while (st.nxt < nchunk && st.iss.size() < C::ACT_AHEAD) {
                t = ring_issue(gs, st, st.nxt, t);
            }
            st.t = t;
        }
        SndState& st = sender_state(gs, owner);
        double t = st.t;
        if (!st.iss.contains(ci)) {
            t = ring_issue(gs, st, ci, t);
        }
        const double land = st.iss.at(ci);
        st.iss.erase(ci);
        t = std::max({t + us(C::C_RES_PRE - C::C_RES_POST), land, st.mc_end}) + us(C::C_RES_POST);
        const auto [te, riss] = mc_send(gi, ci, owner, t);
        SndState& st2 = sender_state(gs, owner);
        st2.mc_end = te;
        gs.chunk_arr[ci] = te + noc::at_clock_us(C::L_NOC_US, 0.0, f);
        gs.snd_mc_end[owner] = te;
        st2.t = riss;
        for (auto& o : gs.x) {
            if (o.snd != owner) {
                o.t = std::max(o.t, *gs.chunk_arr[ci]);
            }
        }
    }

    double act_chunk(int gi, uint32_t ci) {
        auto& gs = groups[gi];
        if (gs.chunk_arr[ci].has_value()) {
            return *gs.chunk_arr[ci];
        }
        if (ci > 0) {
            act_chunk(gi, ci - 1);
        }
        if (ring_c.has_value()) {
            ring_iter(gi, ci);
        } else {
            res_iter(gi, ci);  // RES_RISC
        }
        return *groups[gi].chunk_arr[ci];
    }

    // (BANDS_SIM path) Block b of reader class si: issued when block b - inflight is done (DEPTH requests in flight),
    // its ring slot is free (the reader's own compute popped block b - slots) and, for a forwarder, its previous
    // forward has flushed (FWD_FLUSH_ONLY: wstream reissues after noc_async_writes_flushed); done at max(issue + first
    // response, the previous block + this block at the stream's rate or port phases).
    double weight_block(size_t si, uint32_t b) {
        RState& st = rstate[si];
        if (st.done[b].has_value()) {
            return *st.done[b];
        }
        const Reader& r = *st.r;
        if (b > 0) {
            weight_block(si, b - 1);
        }
        const uint32_t slots = r.D >= NB ? NB : r.D;
        const uint32_t inflight = std::min(slots, C::DEPTH);
        double t = b > 0 ? *st.issue[b - 1] : 0.0;
        if (int64_t(b) - inflight >= 0) {
            t = std::max(t, *st.done[b - inflight]);
        }
        if (slots < NB && int64_t(b) - slots >= 0) {
            const opt p = pop.at(r.core)[b - slots];
            t = std::max(t, p.has_value() ? *p : 0.0);
            if (!r.partners.empty()) {  // FWD_FLUSH_ONLY
                t = std::max(t, st.fwd_flush.has_value() ? *st.fwd_flush : st.fwd_end);
            }
        }
        st.issue[b] = t;
        const double prev_done = b > 0 ? *st.done[b - 1] : 0.0;
        double l1st = st.L1st + (b < inflight ? st.H0 : 0.0);
        if (b < inflight && st.L1st0.has_value()) {  // GLX WLAT_START: the first fill's door wait at u = 1
            l1st = *st.L1st0 + st.H0;
        }
        double d;
        if (st.ph.has_value() && !st.ph->empty()) {
            d = std::max(t + l1st, phase_finish(*st.ph, prev_done, double(r.blk)));
        } else {
            d = std::max(t + l1st, prev_done + double(r.blk) / st.rate);
        }
        // FWD_SERIAL (MEAS_dm s9B / s10.11): the reader's RISC forwards round j - 1 before it takes round j's
        // responses; round j's blocks no earlier than that forward's end + rd1_us per block (FIT2b)
        if (!r.partners.empty()) {  // FWD_SERIAL
            const uint32_t j = b / r.Gw;
            if (j > 0) {
                forward(si, j * r.Gw - 1);
                const double fe = rstate[si].fwd_end_c.at(j - 1);
                d = std::max(d, fe + double(b - j * r.Gw + 1) * rd1_us(r));
            }
        }
        rstate[si].done[b] = d;
        return d;
    }

    // BSM (G4): a forward round's partners have their chunk once its bytes have crossed its busiest NoC0 link at that
    // link's share among the forward rounds of every reader that cross it at the same time (the readers' rounds of
    // the previous clock iteration; the first iteration prices the forward alone)
    // PLAN2: the plan's FwdPre (built on first use)
    const FwdPre& fwd_pre() {
        if (!pl.fwd_pre) {
            auto fp = std::make_shared<FwdPre>();
            for (const auto& r2 : pl.readers) {
                if (!r2.partners.empty()) {
                    const XY src = die.ph(r2.core);
                    std::set<std::pair<XY, XY>> ls;
                    for (const auto& p : r2.partners) {
                        for (const auto& l : Geometry::path0(src, die.ph(p))) {
                            ls.insert(l);
                        }
                    }
                    fp->froutes.emplace_back(r2.core, std::make_pair(std::move(ls), uint32_t(r2.partners.size())));
                }
            }
            const auto& fr = fp->froutes;
            fp->cross.resize(fr.size());
            for (size_t i = 0; i < fr.size(); ++i) {
                for (const auto& l : fr[i].second.first) {
                    std::vector<uint32_t> ks;
                    for (size_t k = 0; k < fr.size(); ++k) {
                        if (fr[k].first != fr[i].first && fr[k].second.first.count(l)) {
                            ks.push_back(uint32_t(k));
                        }
                    }
                    fp->cross[i].push_back(std::move(ks));
                }
            }
            pl.fwd_pre = std::move(fp);
        }
        return *pl.fwd_pre;
    }
    std::map<Core, std::vector<std::pair<uint32_t, std::pair<double, double>>>> fwd_now;
    // -> the round's time on its busiest NoC0 link in cycles: its own bytes (npart copies) + the bytes of the other
    // readers' rounds crossing that link, each pro rata to its overlap in time with this round (fluid sharing at 64
    // B/clk)
    double fwd_overlap_cyc(const Reader& r, uint32_t j, double t0, double nbytes) {
        const auto& froutes = fwd_pre().froutes;
        const Core me = r.core;
        const std::set<std::pair<XY, XY>>* mine = nullptr;
        uint32_t npart = 1;
        for (const auto& [c, v] : froutes) {
            if (c == me) {
                mine = &v.first;
                npart = v.second;
            }
        }
        auto prev_of = [&](const Core& c) -> const std::vector<std::pair<uint32_t, std::pair<double, double>>>* {
            if (!pl.fwd_iv) {
                return nullptr;
            }
            auto it = pl.fwd_iv->find(c);
            return it == pl.fwd_iv->end() ? nullptr : &it->second;
        };
        const double alone = us(double(npart) * nbytes / C::EP_B_PER_CLK);
        double a0 = t0, b0 = t0 + alone;
        if (const auto* pv = prev_of(me)) {
            for (const auto& [jj, ab] : *pv) {
                if (jj == j) {
                    a0 = ab.first;
                    b0 = ab.second;
                }
            }
        }
        const double span = b0 - a0;
        const double t1 = t0 + (alone > span ? alone : span);
        double worst = double(npart) * nbytes;
        if (mine != nullptr) {
            for (const auto& l : *mine) {
                double load = double(npart) * nbytes;
                for (const auto& [core, v] : froutes) {
                    if (core == me || !v.first.count(l)) {
                        continue;
                    }
                    if (const auto* pv = prev_of(core)) {
                        for (const auto& [jj, ab] : *pv) {
                            const auto [a, b_] = ab;
                            const double ov = std::min(b_, t1) - std::max(a, t0);
                            if (ov > 0 && b_ > a) {
                                load += double(v.second) * nbytes * ov / (b_ - a);
                            }
                        }
                    }
                }
                worst = load > worst ? load : worst;
            }
        }
        auto& now = fwd_now[me];
        bool found = false;
        for (auto& [jj, ab] : now) {
            if (jj == j) {
                ab = {t0, t0 + us(worst / C::EP_B_PER_CLK)};
                found = true;
            }
        }
        if (!found) {
            now.emplace_back(j, std::make_pair(t0, t0 + us(worst / C::EP_B_PER_CLK)));
        }
        return worst / C::EP_B_PER_CLK;
    }

    // (BANDS_SIM path) Forward round of blocks [k0, k1) to the partners: after the reader's last block of the round,
    // its previous forward and, with the partners' slots full, their compute of block k1 - 1 - slots (+ L_NOC_US); each
    // partner costs fwd_cyc (FIT2b: each packet's issue, flits and UC_FIX, then the valid word) serially on the RISC, and the
    // round its write barrier (fwd_ack_cyc).
    void forward(size_t si, uint32_t b) {
        const Reader& r = *rstate[si].r;
        const uint32_t Gw = r.Gw;
        const uint32_t k0 = (b / Gw) * Gw;
        const uint32_t k1 = std::min(NB, k0 + Gw);
        if (w_av.at(r.core)[k0].has_value()) {
            return;
        }
        const double done = weight_block(si, k1 - 1);
        RState& st = rstate[si];
        double t = std::max(done, st.fwd_end);
        const uint32_t slots = r.D >= NB ? NB : r.D;
        if (slots < NB && int64_t(k1) - 1 - slots >= 0) {
            double mp = -INF;
            bool any = false;
            for (const auto& p : r.partners) {
                const opt v = pop.at(p)[k1 - 1 - slots];
                const double vv = v.has_value() ? *v : 0.0;
                mp = any ? std::max(mp, vv) : vv;
                any = true;
            }
            t = std::max(t, mp + noc::at_clock_us(C::L_NOC_US, 0.0, f));
        }
        const double nbytes = double(int64_t(k1 - k0) * r.blk);
        st.fwd_start = t;
        double t_link = 0.0;  // FWD_LINK_SHARE off
        if (C::FWD_OVERLAP) {
            const double v = *st.fwd_start + us(fwd_overlap_cyc(r, k0 / Gw, *st.fwd_start, nbytes));
            t_link = v > t_link ? v : t_link;
        }
        for (const auto& p : r.partners) {
            t += us(fwd_cyc(nbytes));
            for (uint32_t bb = k0; bb < k1; ++bb) {
                // BSM: the partner has the chunk when its forward has crossed the shared column links
                w_av.at(p)[bb] = (t_link > t ? t_link : t) + noc::at_clock_us(C::L_NOC_US, 0.0, f);
            }
        }
        if (!r.partners.empty()) {
            t += us(fwd_ack_cyc(r));  // FIT2b: the round's write barrier
        }
        st.fwd_end = t;
        // the data has left the core (flush, not ack): every partner's bytes at 64 B/clk + UC_FIX
        st.fwd_flush = *st.fwd_start + us(double(r.partners.size()) * (nbytes / 64.0 + C::UC_FIX));
        st.fwd_end_c[k0 / Gw] = t;
        for (uint32_t bb = k0; bb < k1; ++bb) {
            w_av.at(r.core)[bb] = t;
        }
    }

    double w_avail(const Core& m, uint32_t b) {
        if (w_av.at(m)[b].has_value()) {
            return *w_av.at(m)[b];
        }
        const size_t si = reader_of.at(m);
        if (!rstate[si].r->partners.empty()) {
            forward(si, b);
        } else {
            w_av.at(m)[b] = weight_block(si, b);
        }
        return *w_av.at(m)[b];
    }

    // ------------------------------------------------------------------------------------------------------------
    // P7 step 2 (DESIGN.md 2.38): the per-block recurrences (weight_block, forward, the activation chunks, the compute
    // loop) as closed forms. Each member's compute end is the latest of its loops' lines: a chain that delivers its
    // first block at F and then one block per period lambda ends its last block at F + (n - 1) lambda; compute adds
    // the rest of the blocks behind the latest arrival (max_j (X_j + the compute after j), taken at the lines' ends
    // and break points). The weight stream (bandwidth over its port phases, DEPTH requests in flight, its slots), the
    // forward rounds (serial on the reader's RISC, the column link shared at its stationary utilisation), the
    // activation chunks (issue, landing, multicast on its shared resource, ring credits) each have one.
    struct WCh {
        double done0 = 0.0, L = 0.0;
        uint32_t inf = 1, slots = 1;
        bool fwd = false;
        uint32_t Gw = 1, J = 1, npart = 0;
        std::vector<double> fe, fs;  // forward rounds: end (after the last partner) and start, per round
        double lam_f = INF;          // the rounds' period
        std::vector<double> pav;     // a partner's chunk availability per round
        std::vector<uint32_t> brk;   // blocks where the port phases change the stream's rate
    };
    std::vector<WCh> wch;
    double pf(const RState& st, double t0, double x) const {
        return (st.ph.has_value() && !st.ph->empty()) ? phase_finish(*st.ph, t0, x) : t0 + x / st.rate;
    }
    double dbw(size_t si, uint32_t k) const {
        const WCh& c = wch[si];
        return k == 0 ? c.done0 : pf(rstate[si], c.done0, double(k) * double(rstate[si].r->blk));
    }
    // block b of reader class si done (bandwidth line; DEPTH requests in flight: every inf blocks one more latency)
    // D(b) = the port phases' fluid finish of b blocks after done0 (exact for piecewise-constant rates); with i = inf
    // requests in flight, block b also waits block b mod i + floor(b / i) first-response latencies L (DESIGN §2.38).
    double w_done(size_t si, uint32_t b) const {
        const WCh& c = wch[si];
        double d = dbw(si, b);
        if (b >= c.inf) {
            d = std::max(d, dbw(si, b % c.inf) + double(b / c.inf) * c.L);
        }
        return d;
    }
    // the activation chunks of a group: chunk ci arrives at A0 + ci lam (the last, partial chunk at its own period)
    struct ACh {
        double A0 = 0.0, lam = 0.0, lam_last = 0.0, mc_full = 0.0;
    };
    std::vector<ACh> ach;
    double a_at(int gi, uint32_t ci) const {
        const ACh& a = ach[size_t(gi)];
        if (ci == 0) {
            return a.A0;
        }
        if (ci + 1 == nchunk) {
            return a.A0 + double(ci - 1) * a.lam + a.lam_last;
        }
        return a.A0 + double(ci) * a.lam;
    }
    // one chunk's multicast of group gi from sender s: (its time on the resources, its issue return after the start)
    // Same multicast cost as mc_send (linked run + valid word, kf, k_same: the bare linked cost),
    // without its timing; per_res accumulates each resource's busy time
    std::pair<double, double> mc_cost(int gi, uint32_t nj, const Core& s, std::map<int, double>* per_res = nullptr) {
        auto& gs = groups[size_t(gi)];
        const auto& g = *gs.g;
        const int64_t nbytes = int64_t(nj) * m_r * kb * act_tb;
        const double k_same = g.S > 1 ? C::MC_SAME_RECT_K : 1.0;
        double tot = 0.0, riss = 0.0;
        bool first = true;
        for (int ri = 0; ri < int(g.rects.size()); ++ri) {
            const auto& rect = g.rects[ri];
            if (rect.cores.size() == 1 && rect.cores[0] == s) {
                continue;
            }
            const double Hh = gs.H.at(s)[ri];
            const double D = double(rect.cores.size());
            const int64_t npk = std::max<int64_t>(1, ceil_div(nbytes, C::PKT));
            const auto [rk, kf] = mset.rk.at({gi, ri});
            const double cy = C::mc_linked_cyc(nbytes, Hh, D);
            const double d = us(cy * kf * k_same);
            // (mc_send: the issue returns after each rectangle's first packets, MC_RISS_PKT)
            riss += npk > 1 ? us(C::MC_FIX + C::MC_HOP * Hh + double(npk - 1) * C::PKT / 64.0 +
                                 double(std::max<int64_t>(0, npk - 2)) * C::MC_LINK_FIX)
                            : us(double(nbytes) / 64.0 + C::MC_FIX);
            first = false;
            tot += d;
            if (per_res) {
                (*per_res)[rk] += d;
            }
        }
        return {tot, first ? 0.0 : riss};
    }
    void closed();

    std::tuple<double, double, Detail> run();
};

// P7 step 2: the closed-form chains (Sim::closed, declared in Sim)
void Sim::closed() {
    // ---- compute, per member: windows of `step` blocks
    // Compute windows: one K block, or KCB blocks when spilling (the packer accumulates fp32 partials per window)
    const uint32_t step = spill ? KCB : 1;
    const uint32_t nw = uint32_t(ceil_div(NB, step));
    std::map<uint32_t, double> blk_c, pack_c;
    for (const auto& [m, wd] : pl.member_w) {
        if (!blk_c.contains(wd)) {
            uint32_t sbh, sbw;
            // Subblock (DESIGN §2.3 Subblock): sbw = largest divisor of the width <= 8, sbh <= sbw with sbh x sbw <= 8
            // (8 tiles = the full-sync fp32 Dst; Spec: Dst capacity). Without spill one subblock covers the member's
            // m_r x width.
            if (spill) {
                sbw = 1;
                for (auto d : hw::divisors(wd)) {
                    if (d <= 8) {
                        sbw = std::max(sbw, d);
                    }
                }
                sbh = 1;
                for (auto d : hw::divisors(m_r)) {
                    if (d * sbw <= 8 && d <= sbw) {
                        sbh = std::max(sbh, d);
                    }
                }
            } else {
                sbh = m_r;
                sbw = wd;
            }
            // cycles per K block: kb x m_r x width tile pairs x mm_pair_cycles (hw: MVMUL phases by fidelity, unpack) +
            // C_BLK_NOC (landing NoC writes); pack_c: the spill window's accumulating pack
            blk_c[wd] =
                double(int64_t(kb) * m_r * wd) * hw::mm_pair_cycles(th, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w)) +
                C::C_BLK_NOC;
            pack_c[wd] = spill ? C::spill_pack_win(th, m_r, wd, sbh, sbw,
                                                   double(int64_t(step) * kb * sbh * sbw) *
                                                       hw::mm_pair_cycles(th, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w)))
                               : 0.0;  // (TINY16: the pack overlapped)
        }
    }
    // ---- weight chains, one per reader class
    wch.assign(rstate.size(), WCh{});
    for (size_t si = 0; si < rstate.size(); ++si) {
        const RState& st = rstate[si];
        const Reader& r = *st.r;
        WCh& c = wch[si];
        c.slots = r.D >= NB ? NB : r.D;
        // requests in flight: the ring's slots, at most DEPTH
        c.inf = std::max<uint32_t>(1, std::min(c.slots, C::DEPTH));
        c.L = st.L1st;
        const double L0 = (st.L1st0.has_value() ? *st.L1st0 : st.L1st) + st.H0;
        // first block: its first response (the first fill's at u = 1 with WLAT_START), and no sooner than its bytes at
        // the stream rate
        c.done0 = std::max(L0, pf(st, 0.0, double(r.blk)));
        if (st.ph.has_value()) {  // the blocks at which the port phases change the rate
            double t = c.done0, bytes = 0.0;
            for (size_t k = 1; k < st.ph->size(); ++k) {
                const double ts = (*st.ph)[k].first;
                if (ts <= t) {
                    continue;
                }
                bytes += (ts - t) * (*st.ph)[k - 1].second;
                t = ts;
                const double b = bytes / double(r.blk);
                if (b < double(NB)) {
                    c.brk.push_back(uint32_t(b));
                }
            }
        }
        if (!r.partners.empty()) {  // forward rounds (FWD_SERIAL: the reader's RISC forwards before reading on)
            c.fwd = true;
            c.Gw = r.Gw;
            c.J = uint32_t(ceil_div(NB, r.Gw));
            c.npart = uint32_t(r.partners.size());
            c.fe.assign(c.J, 0.0);
            c.fs.assign(c.J, 0.0);
            // FWD_SERIAL: the reader's RISC forwards a round before it takes the next round's responses: round j's
            // stream resumes after round j - 1's forward (its first block C_RD1 behind it), then runs at its rate
            double x = 0.0;  // the reader's last block of the previous round
            for (uint32_t j = 0; j < c.J; ++j) {
                const uint32_t k0 = j * c.Gw, k1 = std::min(NB, k0 + c.Gw);
                const double nb_ = double(k1 - k0), blk = double(r.blk);
                const double nbytes = nb_ * blk;
                // the forward's RISC time: per partner fwd_cyc (packets, flits, the valid word) + the write barrier
                const double fc = double(c.npart) * us(fwd_cyc(nbytes)) + us(fwd_ack_cyc(r));
                double own = w_done(si, k1 - 1);
                if (j > 0) {
                    const double fe1 = c.fe[j - 1];
                    // the round's last block: the stream line; the stream resumed after the previous round's last
                    // block; the resumed stream after round j - 1's forward (first block rd1_us behind it); the
                    // rd1_us issue line
                    own = std::max({own, pf(st, x, nbytes), pf(st, fe1 + rd1_us(r), nbytes - blk),
                                    fe1 + nb_ * rd1_us(r)});
                    if (c.slots < NB) {  // FWD_FLUSH_ONLY: with its slots full the reader issues the round's reads
                                         // after the previous round's forward has flushed
                        const double pb = double(int64_t(std::min(NB, j * c.Gw) - (j - 1) * c.Gw) * r.blk);
                        const double flush = c.fs[j - 1] + double(c.npart) * us(pb / 64.0 + C::UC_FIX);
                        own = std::max(own, flush + c.L + nbytes / st.rate);
                    }
                }
                x = own;
                c.fs[j] = j > 0 ? std::max(own, c.fe[j - 1]) : own;
                c.fe[j] = c.fs[j] + fc;
            }
            c.lam_f = c.J > 1 ? (c.fe[c.J - 1] - c.fe[0]) / double(c.J - 1) : INF;
        }
    }
    // the forward rounds' column links: a round of B bytes reaches its partners once B and the bytes of the other
    // forwarders' rounds that cross its busiest link at the same time have crossed it at the link's rate. Rounds are
    // taken where the closed form puts them (round j of reader o on [fs_j, fs_j + w_j]); the round lengths w are
    // the fixed point of these equations (two rounds of substitution from the rounds alone)
    if (std::any_of(wch.begin(), wch.end(), [](const WCh& c) { return c.fwd; })) {
        const FwdPre& fpre = fwd_pre();
        const auto& froutes = fpre.froutes;
        const double epr = C::EP_B_PER_CLK * fk;  // B per us
        auto cls_of = [&](const Core& cc) -> std::optional<size_t> {
            const Core rp = rep_of.count(cc) ? rep_of.at(cc) : cc;
            auto it = reader_of.find(rp);
            if (it == reader_of.end() || !wch[it->second].fwd) {
                return std::nullopt;
            }
            return it->second;
        };
        auto rbytes = [&](size_t si, uint32_t j) {
            const WCh& c = wch[si];
            const uint32_t k0 = j * c.Gw, k1 = std::min(NB, k0 + c.Gw);
            return double(c.npart) * double(int64_t(k1 - k0) * rstate[si].r->blk);
        };
        std::vector<std::vector<double>> wl(rstate.size());
        for (size_t si = 0; si < rstate.size(); ++si) {
            if (wch[si].fwd) {
                wl[si].resize(wch[si].J);
                for (uint32_t j = 0; j < wch[si].J; ++j) {
                    wl[si][j] = rbytes(si, j) / epr;
                }
            }
        }
        // PLAN2: each route's class (cls_of), once per pass; the routes crossing a link come from the plan's FwdPre in
        // routes order (the same terms in the same order as testing every route for the link)
        std::vector<std::optional<size_t>> so_of(froutes.size());
        for (size_t k = 0; k < froutes.size(); ++k) {
            so_of[k] = cls_of(froutes[k].first);
        }
        // two rounds of substitution toward the fixed point (DESIGN §2.38: the iteration count is a choice; the fixed
        // point sits below the simulation's iterated overlap on P3 resident plans, -6 %)
        for (int it = 0; it < 2; ++it) {
            auto nw_ = wl;
            for (size_t si = 0; si < rstate.size(); ++si) {
                WCh& c = wch[si];
                if (!c.fwd) {
                    continue;
                }
                const Core me = rstate[si].r->core;
                const std::vector<std::vector<uint32_t>>* mine = nullptr;
                for (size_t k = 0; k < froutes.size(); ++k) {
                    if (froutes[k].first == me) {
                        mine = &fpre.cross[k];
                    }
                }
                for (uint32_t j = 0; j < c.J; ++j) {
                    const double B = rbytes(si, j);
                    const double t0 = c.fs[j], t1 = t0 + std::max(B / epr, wl[si][j]);
                    double worst = B;
                    if (mine != nullptr) {
                        for (const auto& ks : *mine) {
                            double load = B;
                            for (const uint32_t k : ks) {
                                const auto& so = so_of[k];
                                if (!so) {
                                    continue;
                                }
                                const WCh& o = wch[*so];
                                for (uint32_t jj = (j > 0 ? j - 1 : 0); jj < std::min(o.J, j + 2); ++jj) {
                                    const double a = o.fs[jj], b = a + wl[*so][jj];
                                    const double ov = std::min(b, t1) - std::max(a, t0);
                                    if (ov > 0 && b > a) {
                                        load += rbytes(*so, jj) * ov / (b - a);
                                    }
                                }
                            }
                            worst = std::max(worst, load);
                        }
                    }
                    nw_[si][j] = worst / epr;
                }
            }
            wl.swap(nw_);
        }
        for (size_t si = 0; si < rstate.size(); ++si) {
            WCh& c = wch[si];
            if (!c.fwd) {
                continue;
            }
            c.pav.assign(c.J, 0.0);
            if (c.slots < NB && c.J > 1) {
                // the partners' slots: round j's forward waits for the partners' compute of block k1 - 1 - slots
                // (its slot), which runs Gw blocks after that round's arrival: per slots / Gw rounds one round's
                // link time, its arrival and its compute (the partners' slowest block)
                double cbp = 0.0, wbar = 0.0;
                for (const auto& p : rstate[si].r->partners) {
                    const Core rp = rep_of.count(p) ? rep_of.at(p) : p;
                    if (pl.member_w.count(rp)) {
                        cbp = std::max(cbp, us(blk_c.at(pl.member_w.at(rp))) + us(pack_c.at(pl.member_w.at(rp))) / double(step));
                    }
                }
                for (uint32_t j = 0; j < c.J; ++j) {
                    wbar += wl[si][j] / double(c.J);
                }
                const double per = std::max(1.0, double(c.slots) / double(c.Gw));
                // per slots / Gw rounds: one round's mean link time, two small-message latencies and Gw blocks of the
                // partners' slowest compute (DESIGN §2.38). The factor 2 on L_NOC_US: PROVENANCE UNKNOWN (DESIGN names
                // only the round's arrival).
                const double lam = (wbar + 2 * noc::at_clock_us(C::L_NOC_US, 0.0, f) + double(c.Gw) * cbp) / per;
                for (uint32_t j = 1; j < c.J; ++j) {
                    const double g = c.fs[0] + double(j) * lam;
                    if (g > c.fs[j]) {
                        c.fe[j] += g - c.fs[j];
                        c.fs[j] = g;
                    }
                }
            }
            for (uint32_t j = 0; j < c.J; ++j) {
                // a partner has round j once it has crossed the busiest link and the forward has ended, + the valid
                // word's latency
                c.pav[j] = std::max(c.fs[j] + wl[si][j], c.fe[j]) + noc::at_clock_us(C::L_NOC_US, 0.0, f);
            }
        }
    }
    // ---- activation chunks, one line per group
    ach.assign(groups.size(), ACh{});
    std::map<int, double> res_load;  // per multicast resource, the time one full chunk index takes on it
    std::vector<std::map<int, double>> g_res(groups.size());
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        g_res[size_t(gi)].clear();
        // one full chunk index's multicast time on each resource, over all groups
        mc_cost(gi, std::min(Ga, NB), groups[size_t(gi)].g->senders[0], &g_res[size_t(gi)]);
        for (const auto& [rk, d] : g_res[size_t(gi)]) {
            res_load[rk] += d;
        }
    }
    std::map<int, double> res_first;  // the first chunks' multicasts on a shared resource, in group order
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        auto& gs = groups[size_t(gi)];
        const auto& g = *gs.g;
        ACh& a = ach[size_t(gi)];
        const uint32_t S = g.S;
        auto chunk = [&](uint32_t ci, const Core& s) {  // (issue, landing time after issue start, landing bytes time, xm)
            const uint32_t nj = std::min<uint32_t>(Ga, NB - ci * Ga);
            const int64_t rows = int64_t(nj) * g.m_valid;
            const double req = double(rows) * act_reqs_row(kt8, kr);
            const double I = us(double(req) * cpg + double(rows) * C::C_ROW_ISSUE);
            double lat_ = lat, cl = pl.in_l1 ? l1_cl(s) : 0.0, xm = 0.0;
            if (!pl.in_l1) {
                const auto t3 = page_terms(s);
                cl = t3[0];
                lat_ = t3[1];
                xm = t3[2];
            }
            const double B = us(double(rows * kb) * cl);
            return std::array<double, 4>{I, lat_, B, xm};
        };
        const Core s0 = g.senders[0];
        // first chunk: sender 0 issues its chunks up to ACT_AHEAD, then multicasts chunk 0 once it has landed
        double t = us(C::C_RING_TOP), land0 = 0.0;
        // PRV-5 (DESIGN §2.42): a fused bias. astream_out reads an output core's w bias tiles (one 2 KB page each,
        // from DRAM through the bias's TensorAccessor) and waits on their barrier before its stream: the sender's first
        // issue waits for w page issues, the first response under the weight load and the rest landing (PAGE_NOC's
        // terms). PLN2 (DESIGN.md 2.54, PLN-2): with an L1 input (GATHER: l1s_astream.cpp reads its bias pages the
        // same way, before its stream) the bias pages are still DRAM pages: PAGE_NOC's DRAM terms for a page of the
        // bias tile's bytes (page_terms_at), where PRV-5 left them unpriced
        if (epi.bias) {
            auto mw = pl.member_w.find(s0);
            if (mw != pl.member_w.end() && !(pl.ks > 1 && pl.member_of.at(s0).second > 0)) {
                const double btb = double(hw::dt_tile_bytes(epi.bdt, 32));
                const auto t3 = pl.in_l1 ? page_terms_at(s0, false, btb) : page_terms(s0);
                const double wb = double(mw->second);
                double iss = C::C_PG_ISSUE_DRAM, per = t3[0];
                // PLN (DESIGN §2.50; FAB's open item, §2.41 item 4): under the fabric bit the stream's NoC1 bias pages
                // split (astream_out amm_read_page): each page rd1_pieces(bias tile) <= 1 KiB commands, each further
                // piece its plain issue (RD1_WS_PLAIN); where t3's activation page is not split itself, each page also
                // lands as that many responses (a header flit each) at the smaller request's channel efficiency (PLN2:
                // with an L1 input t3 is the bias page's own terms, split already)
                if (rd1_split() && pl.noc_a == 1 && rd1_ws() >= 0.0 && btb > double(RD1_MAX)) {
                    const double pc = double(rd1_pieces(btb));
                    iss += (pc - 1.0) * rd1_ws();
                    if (!pl.in_l1 && act_tb <= double(RD1_MAX)) {
                        per += (pc - 1.0) * double(noc::FLIT) / noc::LINK_B +
                               btb / noc::ch_bclk(fk / 1e3) * (1.0 / req_eff(double(RD1_MAX)) - 1.0 / req_eff(btb));
                    }
                }
                t += us(wb * iss) + t3[1] + us((wb - 1.0) * per);
            }
        }
        uint32_t nis = 0;
        // R2D4 (DESIGN.md 2.63): GATHER's sender (l1s_astream.cpp) issues up to GATHER_AHEAD of its chunks before its
        // first barrier (a ring: only chunks whose slots are free, (ci + 1) Ga <= Da); astream_out ACT_AHEAD
        const uint32_t ahead = pl.gather_in ? C::GATHER_AHEAD : C::ACT_AHEAD;
        for (uint32_t ci = 0; ci < nchunk && nis < ahead && (nis == 0 || !pl.gather_in || NB <= Da || (ci + 1) * Ga <= Da);
             ci += S, ++nis) {
            const auto q = chunk(ci, s0);
            const double t1 = t + q[0];
            if (ci == 0) {
                land0 = std::max(t + q[1] + q[2], t1 + q[1] + q[3]);
            }
            t = t1;
        }
        // A0: sender 0 issues its first ACT_AHEAD chunks, chunk 0 lands, then PRE / POST (ring: plus the first
        // credits), after the groups ahead of it on its multicast resources, then the multicast and the valid word
        double start = std::max(t + us(C::C_RES_PRE - C::C_RES_POST), land0) + us(C::C_RES_POST);
        const int64_t nrecv = int64_t(g.members.size()) - 1;
        if (ring_c.has_value()) {
            start = std::max(t + us(C::C_RING_PRE - C::C_RING_POST), land0) + us(C::C_RING_POST);
            if (nrecv > 0) {  // the first credits (no chunk before)
                const double v = us(C::C_MEMB_CRED);
                start = std::max(start, std::max(v + us(cred_ret_cyc(die, pl.noc_a, g) + C::C_CRED_RECV * double(nrecv)),
                                                 v + us(C::C_CRED_RET1)) + us(C::C_CRED_SEEN));
            }
        }
        double wait = 0.0;  // the groups before it on its resources run their first chunks first
        for (const auto& [rk, d] : g_res[size_t(gi)]) {
            wait = std::max(wait, res_first[rk]);
            res_first[rk] += d;
        }
        const auto [mc0, riss0] = mc_cost(gi, std::min(Ga, NB), s0);
        a.mc_full = mc0;
        a.A0 = std::max(start, wait) + mc0 + noc::at_clock_us(C::L_NOC_US, 0.0, f);
        auto period = [&](uint32_t ci) {
            const uint32_t nj = std::min<uint32_t>(Ga, NB - ci * Ga);
            const Core& s = g.senders[ci % S];
            const auto q = chunk(ci, s);
            const auto [mc, riss] = mc_cost(gi, nj, s);
            // lam (DESIGN §2.38 step 2): the max of the chunk's multicast + POST, its resource's load per chunk index,
            // the senders' page landing / S, the sender loop (S = 1) or every sender's wait for each chunk (S > 1), and
            // the ring credits
            double lam = mc + us(ring_c.has_value() ? C::C_RING_POST : C::C_RES_POST);  // the multicast after the last
            for (const auto& [rk, d] : g_res[size_t(gi)]) {
                lam = std::max(lam, res_load[rk] * double(nj) / double(std::min(Ga, NB)));  // its shared resource
            }
            lam = std::max(lam, q[2] / double(S));  // the senders' page landing
            // R2D3 (DESIGN.md 2.62): GATHER's lone sender (S = 1): the next chunk's pages come from the band's own
            // shard cores, inside the rectangles its multicast covers on the same NoC, so they land on links the
            // multicast holds (one flit a cycle each): each chunk's landing and multicast run one after the other
            if (pl.gather_in && S == 1) {
                lam = std::max(lam, mc + q[2]);
            }
            if (S == 1) {  // the sender's loop: issue return, loop top, the next chunk's issue, pre
                lam = std::max(lam, riss + us(C::C_RING_TOP) + q[0] +
                                        us(ring_c.has_value() ? C::C_RING_PRE : C::C_RES_PRE));
            } else {  // every sender waits for each chunk's arrival
                lam = std::max(lam, mc + noc::at_clock_us(C::L_NOC_US, 0.0, f) + us(C::C_RING_TOP) +
                                        us(ring_c.has_value() ? C::C_RING_PRE : C::C_RES_PRE));
            }
            if (ring_c.has_value() && nrecv > 0) {  // the credits after the previous multicast
                lam = std::max(lam, mc + us(C::C_VALID_LAST + C::C_MEMB_CRED + C::C_CRED_RET1 + C::C_CRED_SEEN));
                lam = std::max(lam, mc + us(C::C_VALID_FIRST + C::C_MEMB_CRED + cred_ret_cyc(die, pl.noc_a, g) +
                                            C::C_CRED_RECV * double(nrecv) + C::C_CRED_SEEN));
            }
            return lam;
        };
        a.lam = nchunk > 1 ? period(1) : 0.0;
        a.lam_last = nchunk > 1 ? period(nchunk - 1) : 0.0;
    }
    // MC_STARVE: a group's chunk waits for its starving groups' chunk ci + ahead
    {
        // MC_STARVE in closed form: two passes so chains of starving groups settle
        const uint32_t ahead = ring_c.has_value() ? *ring_c : nchunk;
        for (int pass = 0; pass < 2; ++pass) {
            for (int gi = 0; gi < int(groups.size()); ++gi) {
                const auto& g = *groups[size_t(gi)].g;
                for (int ri = 0; ri < int(g.rects.size()); ++ri) {
                    auto hi = mset.hp.find({gi, ri});
                    if (hi == mset.hp.end()) {
                        continue;
                    }
                    for (int hg : hi->second) {
                        ACh& a = ach[size_t(gi)];
                        a.A0 = std::max(a.A0, a_at(hg, std::min<uint32_t>(ahead, nchunk - 1)) + a.mc_full + noc::at_clock_us(C::L_NOC_US, 0.0, f));
                        a.lam = std::max(a.lam, ach[size_t(hg)].lam);
                    }
                }
            }
        }
    }
    // a member's compute end at window wl: the latest over its arrivals X_j (activation, weight) of X_j plus the
    // compute from window j to wl (taken at the lines' ends and break points), and its slot loop
    // PLAN2 (DESIGN.md 2.118): members by index (members order), candidate windows as a sorted vector, the memos as
    // vectors, A / ce_at as member functions of a local context (no std::function, no per-call containers): the same
    // terms in the same order as before
    struct MInfo {
        size_t si;
        int gi;
        bool is_rd;
        double cb, cp;
        std::vector<uint32_t> cand;  // ascending, distinct (the std::set it replaces)
    };
    std::vector<MInfo> mi;
    mi.reserve(members.size());
    for (const auto& m : members) {
        const size_t si = reader_of.at(m);
        const uint32_t wd = pl.member_w.at(m);
        MInfo x{si, member_grp.at(m), rstate[si].r->core == m, us(blk_c.at(wd)), us(pack_c.at(wd)), {0, nw - 1}};
        const WCh& c = wch[si];
        // the arrivals are steps (a chunk's blocks together; a forward round's blocks together): every step's first
        // window, and its last
        for (uint32_t b0 = 0; b0 < NB; b0 += Ga) {
            x.cand.push_back(b0 / step);
            x.cand.push_back((std::min(NB, b0 + Ga) - 1) / step);
        }
        if (c.fwd) {
            for (uint32_t b0 = 0; b0 < NB; b0 += c.Gw) {
                x.cand.push_back(b0 / step);
                x.cand.push_back((std::min(NB, b0 + c.Gw) - 1) / step);
            }
        }
        for (uint32_t b : c.brk) {
            x.cand.push_back(std::min(nw - 1, b / step));
            if (b / step + 1 < nw) {
                x.cand.push_back(b / step + 1);
            }
        }
        std::sort(x.cand.begin(), x.cand.end());
        x.cand.erase(std::unique(x.cand.begin(), x.cand.end()), x.cand.end());
        mi.push_back(std::move(x));
    }
    // ring: chunk ci (>= ring_c) also arrives after the group's compute of chunk ci - ring_c, its credit or its
    // senders' read-ahead, and its multicast (delta)
    std::vector<double> delta(groups.size(), 0.0);
    std::vector<std::vector<size_t>> gmem(groups.size());  // (member indices)
    for (size_t k = 0; k < members.size(); ++k) {
        gmem[size_t(mi[k].gi)].push_back(k);
    }
    struct Ctx {
        Sim& s;
        const std::vector<MInfo>& mi;
        const std::vector<double>& delta;
        const std::vector<std::vector<size_t>>& gmem;
        uint32_t step, nw;
        int pass = 0;
        // P8: A at pass 1 memoised (it reads only a_at, the ring deltas and pass 0's compute ends, all fixed by then;
        // the MC_STARVE and ring terms called it again for every candidate window of every member)
        std::vector<double> a1;
        std::vector<char> a1_has;
        // pass 0 values per member (the ring's second pass reads them): (window, compute end)
        std::vector<std::vector<std::pair<uint32_t, double>>> ce0m;
        // A(gi, ci): chunk ci's arrival in group gi; at pass 1 also MC_STARVE and the ring term (chunk k >= ring_c
        // after the group's pass-0 compute of chunk k - ring_c + delta, later chunks at lam)
        double A(int gi, uint32_t ci) {
            const size_t ai = size_t(gi) * s.nchunk + ci;
            if (pass == 1 && a1_has[ai]) {
                return a1[ai];
            }
            const bool p1 = pass == 1;
            double a = s.a_at(gi, ci);
            if (pass == 1) {  // MC_STARVE: the multicast waits for its starving groups' chunk ci + ahead
                const uint32_t ahead = s.ring_c.has_value() ? *s.ring_c : s.nchunk;
                const auto& g = *s.groups[size_t(gi)].g;
                for (int ri = 0; ri < int(g.rects.size()); ++ri) {
                    auto hi = s.mset.hp.find({gi, ri});
                    if (hi == s.mset.hp.end()) {
                        continue;
                    }
                    for (int hg : hi->second) {
                        if (hg != gi) {
                            a = std::max(a, A(hg, std::min<uint32_t>(ci + ahead, s.nchunk - 1)) +
                                                s.ach[size_t(gi)].mc_full + noc::at_clock_us(C::L_NOC_US, 0.0, s.f));
                        }
                    }
                }
            }
            if (pass == 1 && s.ring_c.has_value() && ci >= *s.ring_c) {
                // chunk k (>= ring_c) after the compute of chunk k - ring_c; the chunks after k follow at the line's
                // period (the senders' issue / landing / multicast loop): the latest over the last ring_c chunks
                pass = 0;  // (the ring term: the first pass's compute)
                const uint32_t rc = *s.ring_c;
                const uint32_t k0 = std::max<uint32_t>(rc, ci >= rc ? ci - std::min(ci - rc, rc) : ci);
                for (uint32_t k = k0; k <= ci; ++k) {
                    const uint32_t lb = std::min(s.NB, (k - rc + 1) * s.Ga) - 1;
                    for (const size_t m : gmem[size_t(gi)]) {
                        a = std::max(a, ce(m, lb / step) + delta[size_t(gi)] + double(ci - k) * s.ach[size_t(gi)].lam);
                    }
                }
                pass = 1;
            }
            if (p1) {
                a1[ai] = a;
                a1_has[ai] = 1;
            }
            return a;
        }
        // compute end of member mk at window wl = max_j (X_j + compute of windows j..wl), X_j = the later of the
        // activation chunk and the weight block (stream line, or the forward round: fe for the reader, pav for a
        // partner); with slots < NB also the slot loop: ce0 + wl x (L + a window's compute) / (slots / step)
        double ce(size_t mk, uint32_t wl) {
            if (pass == 0) {
                for (const auto& [k, v] : ce0m[mk]) {
                    if (k == wl) {
                        return v;
                    }
                }
            }
            const MInfo& x = mi[mk];
            const WCh& c = s.wch[x.si];
            const uint32_t NB = s.NB, Ga = s.Ga;
            auto W = [&](uint32_t b) {
                if (!c.fwd) {
                    return s.w_done(x.si, b);
                }
                const uint32_t j = b / c.Gw;
                return x.is_rd ? c.fe[j] : c.pav[j];
            };
            double ce_ = 0.0, ce0 = 0.0;
            auto at = [&](uint32_t j) {
                const uint32_t b1 = std::min(NB, (j + 1) * step);
                return std::max(pass == 1 ? 0.0 : s.a_at(x.gi, (b1 - 1) / Ga), W(b1 - 1));
            };
            auto upto = [&](uint32_t j) {  // compute from window j through window wl
                const uint32_t b1 = std::min(NB, (wl + 1) * step);
                return double(b1 - j * step) * x.cb + double(wl + 1 - j) * x.cp;
            };
            auto visit = [&](uint32_t j) {
                const uint32_t b1 = std::min(NB, (j + 1) * step);
                double X = at(j);
                if (pass == 1) {
                    X = std::max(X, A(x.gi, (b1 - 1) / Ga));
                }
                ce_ = std::max(ce_, X + upto(j));
                if (j == 0) {
                    ce0 = X + double(b1) * x.cb + x.cp;
                }
            };
            // the candidate windows up to wl, then wl, then (the arrivals are steps: a forward round's blocks
            // together, a chunk's blocks together) the latest of X_j + the compute after it lies at a step's first
            // window: the round's and the chunk's holding wl
            for (uint32_t j : x.cand) {
                if (j > wl) {
                    break;
                }
                visit(j);
            }
            visit(wl);
            {
                const uint32_t bl = std::min(NB, (wl + 1) * step) - 1;
                visit(((bl / Ga) * Ga) / step);
                if (c.fwd) {
                    visit(((bl / c.Gw) * c.Gw) / step);
                }
            }
            if (c.slots < NB && wl > 0) {  // the slots: block b's read waits for block b - slots' compute
                const double per = double(std::max<uint32_t>(1, c.slots / step));
                const double lam_s = (c.L + double(step) * x.cb + x.cp) / per;
                ce_ = std::max(ce_, ce0 + double(wl) * lam_s);
            }
            if (pass == 0) {
                ce0m[mk].emplace_back(wl, ce_);
            }
            return ce_;
        }
    };
    Ctx cx{*this, mi, delta, gmem, step, nw};
    cx.a1.assign(groups.size() * size_t(nchunk), 0.0);
    cx.a1_has.assign(groups.size() * size_t(nchunk), 0);
    cx.ce0m.resize(members.size());
    // the ring loop when the activation paces it (compute right after each chunk): its period on the line
    // Ring paced by the activation: delta = max(credit path, the senders' read-ahead landing + C_RING_POST) + the
    // multicast + L_NOC_US; the ring of ring_c chunks turns once per (a chunk's blocks of member compute + delta), so
    // lam >= that / ring_c
    if (ring_c.has_value() && *ring_c > 0) {
        for (int gi = 0; gi < int(groups.size()); ++gi) {
            const auto& g = *groups[size_t(gi)].g;
            const int64_t nrecv = int64_t(g.members.size()) - 1;
            const Core& s = g.senders[0];
            const uint32_t nj = std::min(Ga, NB);
            const int64_t rows = int64_t(nj) * g.m_valid;
            const double req = double(rows) * act_reqs_row(kt8, kr);
            double lat_ = lat, cl = pl.in_l1 ? l1_cl(s) : 0.0, xm = 0.0;
            if (!pl.in_l1) {
                const auto t3 = page_terms(s);
                cl = t3[0];
                lat_ = t3[1];
                xm = t3[2];
            }
            const double I = us(double(req) * cpg + double(rows) * C::C_ROW_ISSUE);
            const double land = us(C::C_RA_STEP) + std::max(lat_ + us(double(rows * kb) * cl), I + lat_ + xm) +
                                us(C::C_RING_POST);
            double cred = us(C::C_RING_PRE);
            if (nrecv > 0) {
                cred = std::max(cred, us(std::max(C::C_CRED_RET1, cred_ret_cyc(die, pl.noc_a, g) + C::C_CRED_RECV * double(nrecv)) +
                                         C::C_CRED_SEEN));
            }
            auto xi = xcg.find(gi);
            if (xi != xcg.end() && nrecv > 0) {  // MC_XCRED: the credit waits out a multicast of a group sharing its
                                                 // resource that overlaps the credit window
                for (int gj : xi->second) {
                    cred = std::max(cred, ach[size_t(gj)].mc_full + us(C::C_CRED_RET1 + C::C_CRED_SEEN));
                }
            }
            delta[size_t(gi)] = std::max(cred, land) + ach[size_t(gi)].mc_full + noc::at_clock_us(C::L_NOC_US, 0.0, f);
            double cbm = 0.0;
            for (const size_t m : gmem[size_t(gi)]) {
                cbm = std::max(cbm, mi[m].cb + mi[m].cp / double(step));
            }
            ACh& a = ach[size_t(gi)];
            const double lr = (double(nj) * cbm + delta[size_t(gi)]) / double(*ring_c);
            a.lam = std::max(a.lam, lr);
            a.lam_last = std::max(a.lam_last, lr);
        }
    }
    for (size_t k = 0; k < members.size(); ++k) {
        cx.ce(k, nw - 1);
    }
    if (ring_c.has_value()) {
        cx.pass = 1;
    }
    for (size_t k = 0; k < members.size(); ++k) {
        const Core& m = members[k];
        const uint32_t wd = pl.member_w.at(m);
        comp_end[m] = cx.ce(k, nw - 1);
        // busy cycles for the TDP activity: every block's compute and every window's pack, times the class's member
        // count
        const double cyc = double(NB) * blk_c.at(wd) + double(nw) * pack_c.at(wd);
        const double tb = tiny_busy(w, th, cyc, double(int64_t(NB) * kb * m_r * wd), bands_sub_class(m_r, wd, spill)) *
                          mult.at(m);  // (NAT14: tiny tiles at their FPU duty)
        busy += tb;
        if (th < 32) {  // TINY11: reported (terms tiny_cyc / tiny_kcyc / tiny_mv)
            tiny_cyc += cyc * mult.at(m);
            tiny_kcyc += tb;
            tiny_mv += double(int64_t(NB) * kb * m_r * wd) * double(hw::mvmul_pair_cycles(th, w.fidelity)) * mult.at(m);
        }
    }
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        groups[size_t(gi)].chunk_arr[nchunk - 1] = cx.A(gi, nchunk - 1);
    }
    cx.pass = 0;
    for (size_t si = 0; si < rstate.size(); ++si) {
        const WCh& c = wch[si];
        // hand-over to the tails: each class's last weight block (a forwarder's ends with its last forward's start)
        rstate[si].done[NB - 1] = c.fwd ? std::max(w_done(si, NB - 1), c.fs[c.J - 1]) : w_done(si, NB - 1);
    }
    // the multicast bytes (det.noc_bytes): every non-solo rectangle carries every block's activation once
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        const auto& g = *groups[size_t(gi)].g;
        for (const auto& rect : g.rects) {
            if (rect.cores.size() == 1 &&
                std::find(g.senders.begin(), g.senders.end(), rect.cores[0]) != g.senders.end()) {
                continue;
            }
            mc_bytes += double(int64_t(NB) * m_r * kb * act_tb);
        }
    }
}

// P7: AMM_DEBUG BANDS_SIM=1 prices BANDS by the per-block simulation (A / B only, an offline reference)
// Debug hook BANDS_SIM (_debug.py; read through the generation counter, once per hook-table change): "1" prices BANDS
// by the per-block simulation instead of Sim::closed; default unset: the closed form. An offline reference, A / B only
// (DESIGN §2.38 step 2).
bool bands_sim() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("BANDS_SIM", "") == "1";
        gen = g;
    }
    return on;
}

std::tuple<double, double, Detail> Sim::run() {
    NB = pl.NB;
    kb = pl.kb;
    m_r = pl.m_r;
    th = pl.th;
    Ga = pl.Ga;
    nchunk = pl.nchunk;
    Da = pl.Da;
    KCB = pl.KCB;
    ks = pl.ks;
    spill = pl.spill;
    act_tb = pl.act_tb;
    std::tie(ch_b, bank_eff) = channel_rates(w, die, pl, f);
    // t_link: the busiest link's weight bytes at 64 B/clk; t_bank: the busiest bank's bytes at its channel rate.
    // stretch = t_link / t_bank (>= 1) slows every reader uniformly when a link is hotter than the banks: an assumption
    // (CONSTANTS_REGISTER [A]), not a per-link share.
    const double t_link = link_load(die, pl) / (C::EP_B_PER_CLK * fk);
    double t_bank = 0;
    for (int b = 0; b < 8; ++b) {
        const double v = bank_eff[b] / (ch_b[b] * 1e3);
        t_bank = b == 0 ? v : std::max(t_bank, v);
    }
    const double stretch = t_bank > 0 ? std::max(1.0, t_link / t_bank) : 1.0;
    std::map<uint32_t, double> cyc_pair;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> sub_hw;  // (TINY16: the subblock of a width)
    auto pair_cyc = [&](uint32_t wd) {
        auto it = cyc_pair.find(wd);
        if (it != cyc_pair.end()) {
            return it->second;
        }
        uint32_t sbh, sbw;
        if (spill) {
            sbw = 1;
            for (auto d : hw::divisors(wd)) {
                if (d <= 8) {
                    sbw = std::max(sbw, d);
                }
            }
            sbh = 1;
            for (auto d : hw::divisors(m_r)) {
                if (d * sbw <= 8 && d <= sbw) {
                    sbh = std::max(sbh, d);
                }
            }
        } else {
            sbh = m_r;
            sbw = wd;
        }
        sub_hw[wd] = {sbh, sbw};
        return cyc_pair[wd] = hw::mm_pair_cycles(th, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w));
    };
    all_members = pl.member_order;
    for (const auto& ag : pl.agroups) {
        GState gs;
        gs.g = &ag;
        groups.push_back(std::move(gs));
    }
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        for (const auto& m : groups[gi].g->members) {
            member_grp[m] = gi;
        }
    }
    lat = pl.in_l1 ? noc::at_clock_us(C::L_L1_US, 0.0, f) : noc::at_clock_us(C::L_PAGE_DRAM_US, noc::G_DOOR_NS, f);  // PIN-1
    if (pl.ub.has_value()) {
        ub = *pl.ub;
    }
    std::map<int, double> caps;
    for (int i = 0; i < int(pl.readers.size()); ++i) {
        caps[i] = pl.readers[i].piece / pl.readers[i].iss * fk;  // ISR: the issue loop's cycles
    }
    const auto phases = port_phases(die, pl, ch_b, bank_eff, stretch, caps);  // BANK_PORT_RR
    for (const auto& r : pl.readers) {
        nrd_bank[r.bank] += 1;
        pcs_bank[r.bank] += std::min(r.piece, double(r.blk));
    }
    std::vector<RState> all;
    for (int i = 0; i < int(pl.readers.size()); ++i) {
        const auto& r = pl.readers[i];
        RState st;
        st.r = &r;
        // a reader's stream rate: its bytes' share of its bank's channel (bank bytes include the activation pages), /
        // stretch, capped by its issue loop (piece / C_ISS_* x f, DESIGN §2.25)
        double rate = ch_b[r.bank] * 1e3 * double(int64_t(r.blk) * r.nb) / std::max(bank_eff[r.bank], 1.0) / stretch;
        rate = std::min(rate, r.piece / r.iss * fk);
        st.rate = rate;
        const double cap = r.piece / r.iss * fk;
        auto pi = phases.find(i);
        if (pi != phases.end()) {
            std::vector<std::pair<double, double>> ph;
            for (const auto& [t, v] : pi->second) {
                ph.emplace_back(t, std::min(v, cap));
            }
            st.ph = ph;
        }
        st.issue.assign(NB, std::nullopt);
        st.done.assign(NB, std::nullopt);
        st.L1st = l_first(r);  // WLAT_NOC
        if (wlat_start()) {
            st.L1st0 = l_first(r, true);
        }
        st.H0 = 0.0;
        all.push_back(std::move(st));
    }
    // identical readers -> one representative per class
    struct Key {
        double rate;
        std::optional<std::vector<std::pair<double, double>>> ph;
        double H0;
        uint32_t blk, D, Gw, w, band;
        double piece;
        int grp;
        std::vector<int> pgrp;
        bool operator==(const Key&) const = default;
    };
    std::vector<std::pair<Key, size_t>> classes;
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& st = all[i];
        const auto& r = *st.r;
        Key k{st.rate, st.ph, st.H0, r.blk, r.D, r.Gw, r.w, r.band, r.piece, member_grp.at(r.core), {}};
        for (const auto& p : r.partners) {
            k.pgrp.push_back(member_grp.at(p));
        }
        size_t rep = all.size();
        for (const auto& [kk, ri] : classes) {
            if (kk == k) {
                rep = ri;
                break;
            }
        }
        if (rep == all.size()) {
            classes.emplace_back(k, i);
            rep = i;
        }
        rep_of[r.core] = all[rep].r->core;
        for (size_t q = 0; q < r.partners.size(); ++q) {
            rep_of[r.partners[q]] = all[rep].r->partners[q];
        }
    }
    for (const auto& m : all_members) {
        mult[rep_of.at(m)] += 1;
    }
    for (const auto& [k, i] : classes) {
        rstate.push_back(std::move(all[i]));
    }
    for (const auto& m : all_members) {
        if (rep_of.at(m) == m) {
            members.push_back(m);
        }
    }
    for (const auto& m : members) {
        w_av[m].assign(NB, std::nullopt);
        pop[m].assign(NB, std::nullopt);
        comp_end[m] = 0.0;
    }
    for (size_t si = 0; si < rstate.size(); ++si) {
        reader_of[rstate[si].r->core] = si;
        for (const auto& p : rstate[si].r->partners) {
            reader_of[p] = si;
        }
    }
    for (auto& gs : groups) {
        for (const auto& m : gs.g->members) {
            if (rep_of.at(m) == m) {
                gs.sim_members.push_back(m);
            }
        }
        for (const auto& s : gs.g->senders) {
            gs.snd_mc_end[s] = 0.0;
        }
        gs.chunk_arr.assign(nchunk, std::nullopt);
        for (const auto& s : gs.g->senders) {
            std::vector<double> h;
            for (const auto& r : gs.g->rects) {
                h.push_back(mc_hops(die, s, r.noc0, pl.noc_a));
            }
            gs.H[s] = h;
        }
    }
    if (!pl.mc_res.has_value()) {
        pl.mc_res = mc_resources(die, pl, pl.agroups);
    }
    const McRes& res = *pl.mc_res;
    mset = mc_sets(res);
    soft_kf(res);
    for (const auto& k_ : res.xc) {  // MC_XCRED
        auto& s = xcg[k_.first];
        for (const auto& kk : res.xc) {
            if (kk.first != k_.first && res.res.at(kk) == res.res.at(k_)) {
                s.insert(kk.first);
            }
        }
    }
    if (pl.in_l1) {  // FIT2b: the L1 page landing per sender (DRAM input: PAGE_NOC's page_terms)
        l1pg = l1_page_cyc(die, pl);
    }
    if (Da < NB) {
        // ring depth in chunks (Da activation blocks, Ga blocks per chunk); resident when Da >= NB
        ring_c = Da / Ga;
    }
    kt8 = w.kt8;
    kr = w.kr;
    cpg = pl.in_l1 ? C::C_PG_ISSUE_L1 : C::C_PG_ISSUE_DRAM;

    if (!bands_sim()) {
        closed();
    } else {
    // ---- compute
    // (BANDS_SIM path) the per-window compute loop
    const uint32_t step = spill ? KCB : 1;
    std::map<uint32_t, double> blk_cyc, pack;
    for (const auto& [m, wd] : pl.member_w) {
        if (!blk_cyc.contains(wd)) {
            blk_cyc[wd] = double(int64_t(kb) * m_r * wd) * pair_cyc(wd) + C::C_BLK_NOC;
            const auto [sbh, sbw] = sub_hw.at(wd);
            pack[wd] = spill ? C::spill_pack_win(th, m_r, wd, sbh, sbw, double(int64_t(step) * kb * sbh * sbw) * pair_cyc(wd))
                             : 0.0;  // (TINY16: the pack overlapped)
        }
    }
    for (uint32_t b0 = 0; b0 < NB; b0 += step) {
        const uint32_t b1 = std::min(NB, b0 + step);
        std::map<int, double> ta_g;
        for (const auto& m : members) {
            const uint32_t wd = pl.member_w.at(m);
            const int gi = member_grp.at(m);
            double ta;
            auto it = ta_g.find(gi);
            if (it != ta_g.end()) {
                ta = it->second;
            } else {
                bool first = true;
                ta = 0;
                for (uint32_t ci = b0 / Ga; ci <= (b1 - 1) / Ga; ++ci) {
                    const double v = act_chunk(gi, ci);
                    ta = first ? v : std::max(ta, v);
                    first = false;
                }
                ta_g[gi] = ta;
            }
            double tw;
            if (w_av.at(m)[b1 - 1].has_value()) {
                tw = *w_av.at(m)[b1 - 1];
            } else {
                tw = w_avail(m, b1 - 1);
            }
            for (uint32_t bb = b0; bb + 1 < b1; ++bb) {
                if (!w_av.at(m)[bb].has_value()) {
                    w_avail(m, bb);
                }
            }
            double ce = comp_end.at(m);
            double t0 = ta > tw ? ta : tw;
            if (ce > t0) {
                t0 = ce;
            }
            const double cyc = double(b1 - b0) * blk_cyc.at(wd) + pack.at(wd);
            {
                const double tb = tiny_busy(w, th, cyc, double(int64_t(b1 - b0) * kb * m_r * wd), bands_sub_class(m_r, wd, spill)) *
                                  mult.at(m);  // (NAT14; TINY4: the subblock's class)
                busy += tb;
                if (th < 32) {  // TINY11: the tiny compute's cycles and their TDP activity, reported (terms tiny_cyc / tiny_kcyc / tiny_mv)
                    tiny_cyc += cyc * mult.at(m);
                    tiny_kcyc += tb;
                    tiny_mv += double(int64_t(b1 - b0) * kb * m_r * wd) * double(hw::mvmul_pair_cycles(th, w.fidelity)) * mult.at(m);
                }
            }
            ce = comp_end[m] = t0 + cyc / fk;
            for (uint32_t bb = b0; bb < b1; ++bb) {
                pop.at(m)[bb] = ce;
            }
        }
    }

    }

    // ---- tails
    for (const auto& m : all_members) {
        if (!comp_end.contains(m)) {
            comp_end[m] = comp_end.at(rep_of.at(m));
        }
    }
    std::map<Core, double> ends, epi_end;
    // NAT20 (DESIGN.md 2.82 "Price"): a row-major output: each member's row writer end (its own chain) and the row
    // segments' door time per bank (us), summed over the members
    std::map<Core, double> rm_wend;
    double rm_door = 0.0;
    std::vector<std::pair<Core, double>> ends_order, out_starts;
    std::map<Core, std::vector<double>> part_arr;
    auto set_end = [&](const Core& m, double v) {
        if (!ends.contains(m)) {
            ends_order.emplace_back(m, 0.0);
        }
        ends[m] = v;
    };
    for (const auto& m : all_members) {
        const auto [gidx, bi] = pl.member_of.at(m);
        const uint32_t wd = pl.member_w.at(m);
        if (ks > 1 && bi > 0) {
            // K split (ks > 1): bands 1..ks-1 send fp32 partials (m_r x width x th x 32 x 4 B) to band 0; xch_cycles at
            // its link share under the readers' responses only while some weight reader still streams (XCH_LOAD_T, DESIGN §2.18
            // N2; FIT2b: in place of XCH_WORST)
            bool ld = false;  // XCH_LOAD_T
            for (const auto& st : rstate) {
                if (!st.done[NB - 1].has_value() || *st.done[NB - 1] > comp_end.at(m)) {
                    ld = true;
                    break;
                }
            }
            const Core b0 = pl.lay.groups[gidx].cores[0];
            const double t = comp_end.at(m) + us(xch_cycles(double(int64_t(m_r) * wd * th * 32 * 4),
                                                            double(noc::hops(pl.noc_a, die.ph(m), die.ph(b0))),
                                                            ld ? xch_share(m, b0) : 1e9));
            part_arr[pl.lay.groups[gidx].cores[0]].push_back(t);
            set_end(m, t);
        }
    }
    for (const auto& m : all_members) {
        const auto [gidx, bi] = pl.member_of.at(m);
        if (ks > 1 && bi > 0) {
            continue;
        }
        const uint32_t wd = pl.member_w.at(m);
        double t = comp_end.at(m);
        const uint32_t ntile = m_r * wd;
        double cy;
        // Output stage on the pack thread (MEAS_cp s5): no spill: bf16 pack per tile + pass; bias: accumulating pack +
        // copy-out + the bias tile's unpack; spill: (K split: copy-add of the ks - 1 partials) copy-out per tile +
        // pass. Then the fused activation's tail (hw::act_tail_cycles). The output starts no earlier than the group's
        // last chunk.
        if (!spill && !epi.bias) {
            cy = ntile * C::C_PACK_BF16 + C::C_PACK_BF16_PASS;
        } else if (!spill) {  // NAT bias: Dst -> fp32 partials (one accumulating pack each), then the copy-out with the bias
            cy = ntile * (C::C_PACK_ACC + C::C_COPY + C::C_BIAS_UNPACK) + C::C_COPY_PASS;
        } else {
            if (ks > 1) {
                double mx = t;
                auto pi = part_arr.find(m);
                if (pi != part_arr.end()) {
                    for (double v : pi->second) {
                        mx = std::max(mx, v);
                    }
                }
                t = mx + us(double(ks - 1) * ntile * C::C_COPY_ACC);
            }
            cy = ntile * (C::C_COPY + (epi.bias ? C::C_BIAS_UNPACK : 0.0)) + C::C_COPY_PASS;
        }
        t += us(cy + hw::act_tail_cycles(epi.act, ntile, pl.M, th));
        busy += cy;
        if (epi.rm) {
            // NAT20 (DESIGN.md 2.82 "Price"): compute.cpp untilizes the member's m_r tile rows one call each (U) into the
            // two-row ring; astream_out writes each tile row (Rw: its issue; the doors' pace is rm_door from the first
            // row). The writer ends m_r Rw after the first row (it binds) or one Rw after the last row (the untilize
            // binds); the ring only stalls the untilize, not the writer's end
            const double U = cost2d::rm_untilize_cycles(wd, 1, epi.odt == Dt::BF16 && wd >= 2, false);
            // (astream_out's AMM_OCOL column map of an in-place weight: one request per tile and datum row)
            const int64_t runs = cost2d::rm_runs(wd, w.out_perm);
            const double Rw = cost2d::rm_row_issue_cycles(runs);
            busy += double(m_r) * U;
            rm_wend[m] = t + us(std::max(double(m_r) * Rw + U, double(m_r) * U + Rw));
            const double ob = 2.0 * hw::out_scale(epi.act, epi.odt);
            rm_door += us(double(m_r) * 32.0 / 8.0 * double(runs) *
                          cost2d::rm_door_seg_cycles(double(std::max<uint32_t>(1, wd) * 32) * ob / double(runs), 1, f));
            t += us(U);  // (its first row: the writer's and the doors' start)
        }
        epi_end[m] = t;
        t = std::max(t, act_chunk(member_grp.at(m), nchunk - 1));
        out_starts.emplace_back(m, t);
    }
    const double out_tb = double(th * 64) * hw::out_scale(epi.act, epi.odt);
    const bool half32 = epi.half32 && th == 16;
    const double zb = half32 ? std::min(1024.0, out_tb) : 0.0;
    const int wpt = half32 ? 2 : 1;
    double tot_out = 0;
    std::map<Core, int64_t> nt;
    for (const auto& [m, t] : out_starts) {
        const int mv = groups[member_grp.at(m)].g->m_valid;
        const auto& g_ = pl.lay.groups[pl.member_of.at(m).first];
        int64_t cols = 0;
        for (uint32_t n = 0; n < pl.member_w.at(m); ++n) {
            if (g_.strip.c0 + n < w.Nt) {
                ++cols;
            }
        }
        nt[m] = mv * cols;
        tot_out += double(nt[m]) * (out_tb + zb);
    }
    double wr_delay = 0.0;
    // R2 WR_CHAN: output pages written while their channel's weight readers stream delay them (per page its door ingest
    // or its bytes at the channel rate, pages / 8 per bank); goes to det.wr_delay for plan_bands' wr_tie only, not into the
    // price (WR_CHAN_PRICE off, DESIGN §2.3, §4 R2-1).
    if (!pl.out_l1 && !out_starts.empty()) {  // WR_CHAN (detail only: WR_CHAN_PRICE off)
        std::vector<std::pair<Core, double>> order = out_starts;
        std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
        bool have = false;
        for (const auto& st : rstate) {
            const uint32_t b = st.r->bank;
            if (!st.done[NB - 1].has_value()) {
                continue;
            }
            const double e = *st.done[NB - 1];
            double W = 0;
            for (const auto& [m, t] : order) {
                if (t < e) {
                    W += double(nt.at(m)) / 8.0;
                }
            }
            if (W <= 0) {
                continue;
            }
            // FIT2b: a page's write at its door, the later of the door's ingest of its packets (noc::wr_door_cyc) and
            // its bytes at the channel rate (was wpt x REQ_A_CYC + the bytes at the channel rate)
            const double pg = (out_tb + zb) / double(wpt);
            const double d = us(W * double(wpt) * std::max(noc::wr_door_cyc(pg), pg / (ch_b[b] * 1e3 / fk)));
            wr_delay = have ? std::max(wr_delay, d) : std::max(0.0, d);
            have = true;
        }
    }
    double t_first = out_starts.empty() ? 0.0 : out_starts[0].second;
    for (const auto& [m, t] : out_starts) {
        t_first = std::min(t_first, t);
    }
    double t_w = 0.0;
    std::optional<std::map<Core, double>> fin;
    if (pl.out_l1 && pl.out_geo.has_value()) {
        // ISR-5 (_cost_bands.simulate): an L1-sharded output's writes on their NoC0 routes; in the order the members'
        // outputs become ready, a member's writes take each of its links from the later of its ready time and the
        // link's previous user, for its bytes on that link (EP_B_PER_CLK per cycle)
        const auto& ol = out_l1_links(w, epi, pl, die);
        std::vector<std::pair<Core, double>> order = out_starts;
        std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& y) {
            return std::make_pair(x.second, x.first) < std::make_pair(y.second, y.first);
        });
        std::map<noc::Link, double> avail;
        fin.emplace();
        for (const auto& [m, t] : order) {
            double e_ = t;
            if (auto it = ol.find(m); it != ol.end()) {
                for (const auto& [l, nbytes] : it->second) {
                    auto a_it = avail.find(l);
                    const double a_ = std::max(a_it == avail.end() ? 0.0 : a_it->second, t) + us(nbytes / C::EP_B_PER_CLK);
                    avail[l] = a_;
                    e_ = std::max(e_, a_);
                }
            }
            (*fin)[m] = e_;
        }
    } else if (pl.out_l1) {
        // FIT2b (DESIGN.md 2.48): an L1-interleaved output's writes on their routes, in place of BW_W_L1 (700 B/clk, an
        // aggregate cap fitted over MEAS_dm s1). Each member writes its pages to the cores of the L1 banks, taken
        // uniform over the die (the allocator's shuffled bank map is not read): every link of the route member -> core
        // on noc_a (its injection, hops and the core's ejection) carries 1 / N of the member's bytes; the write phase
        // passes the busiest link's bytes at EP_B_PER_CLK (one flit per cycle), as BSM2's DRAM write phase does
        if (!pl.owl1_mx) {
            std::vector<double> load(RIX_N, 0.0);
            const double N = double(std::max<size_t>(1, die.phys_order.size()));
            for (const auto& [m, n_] : nt) {
                const double mb = double(n_) * (out_tb + zb) / N;
                const XY src = die.ph(m);
                for (const auto& [cd, d] : die.phys_order) {
                    if (d != src) {
                        route_ix(pl.noc_a, src, d, [&](size_t k) { load[k] += mb; });
                    }
                }
            }
            pl.owl1_mx = *std::max_element(load.begin(), load.end());
        }
        t_w = us(*pl.owl1_mx / C::EP_B_PER_CLK);
    } else {
        // BSM2: the write phase on its routes: the busiest resource (a link of a page's route on noc_a, or its bank's
        // door) passes one 2 KB page per noc::wr_door_cyc once the path backs up (replaced the old aggregate write cap)
        const double mx = write_load_max(w, epi, pl, die);
        // PWR (2.33 round 16): pages of the output's tile size, each noc::wr_door_cyc(page) (per packet + per flit)
        const double otb = double(pl.th * 64) * hw::out_scale(epi.act, epi.odt);
        // pages through the busiest resource x the door's time per page: noc::wr_door_cyc = N14's 45.8 cycles per 2 KB
        // scaled by the page bytes (default), or the held PWR probe form WR_DOOR_PKT + WR_DOOR_FLIT x flits with debug
        // hook WRDOOR=1 (DESIGN §2.33 round 16, §2.18 BSM2)
        t_w = us(mx / otb * noc::wr_door_cyc(otb));
        if (epi.rm) {  // NAT20: the same bytes on the same routes, as row segments through the doors (the later binds)
            t_w = std::max(t_w, rm_door);
        }
    }
    for (const auto& [m, t] : out_starts) {
        const double iss = epi.rm ? (rm_wend.count(m) ? std::max(0.0, rm_wend.at(m) - t) : 0.0)  // NAT20: the row writer
                           : nt.at(m) ? us(C::C_WPAGE0 + C::C_WPAGE * double(std::max<int64_t>(wpt * nt.at(m) - 1, 0)))
                                      : 0.0;
        // member end = max(its own write issue, the write phase from the first member's output) + the write barrier
        // (L_WR_US DRAM, L_L1_US L1); KRN (DESIGN.md 2.41): a posted DRAM output closes with the fence instead.
        // Fence-early (astream_out.cpp; debug FENCE_EARLY=all only, KRN7): the banks written before the member's last
        // tile are fenced while that tile is computed; after the last write only its page's bank is read
        // (ROWS_HALF_ZERO's zero half: the same page): noc::fence_cyc(1). Default: the flush-first fence over the
        // member's banks
        const int fence_nb =
            fence_early_astream() ? 1 : int(std::min<int64_t>(8, std::max<int64_t>(1, wpt * nt.at(m))));
        const double lwr = pl.out_l1 ? noc::at_clock_us(C::L_L1_US, 0.0, f) : out_posted() ? us(noc::fence_cyc(fence_nb)) : noc::at_clock_us(C::L_WR_US, noc::G_DOOR_NS, f);
        set_end(m, std::max(t + iss, fin ? fin->at(m) : t_first + t_w) + lwr);
    }
    double end = -INF;
    for (const auto& [m, v] : ends) {
        end = std::max(end, v);
    }
    if (C::FWD_OVERLAP && !fwd_now.empty()) {  // BSM: this pass's forward rounds, for the next iteration's link sharing
        std::map<Core, std::vector<std::pair<uint32_t, std::pair<double, double>>>> full;
        for (const auto& st_ : rstate) {  // every reader of a class shares its representative's rounds
            auto it = fwd_now.find(st_.r->core);
            full[st_.r->core] = it != fwd_now.end() ? it->second
                                                    : std::vector<std::pair<uint32_t, std::pair<double, double>>>{};
        }
        for (const auto& r2 : pl.readers) {
            auto ri = rep_of.find(r2.core);
            const Core rep = ri != rep_of.end() ? ri->second : r2.core;
            if (!full.count(r2.core) && full.count(rep)) {
                full[r2.core] = full[rep];
            }
        }
        pl.fwd_iv = full;
    }
    // u_b = min(1, bank time / end): carried to the next clock iteration (the source of the iteration-path dependence
    // noted in DESIGN §2.38)
    if (end > 0) {  // WLAT_NOC: each bank's busy fraction for the next iteration's door wait
        std::map<uint32_t, double> u;
        for (uint32_t b = 0; b < 8; ++b) {
            if (ch_b[b] > 0) {
                u[b] = std::min(1.0, (bank_eff[b] / (ch_b[b] * 1e3)) / end);
            }
        }
        pl.ub = u;
    }
    double sbe = 0;
    for (double v : bank_eff) {
        sbe += v;
    }
    Detail det;
    det.t_bank = t_bank;
    det.t_link = t_link;
    double ae = -INF;
    for (const auto& gs : groups) {
        for (const auto& v : gs.chunk_arr) {
            ae = std::max(ae, v.value_or(-INF));
        }
    }
    det.act_end = ae;
    double we = -INF;
    for (const auto& st : rstate) {
        we = std::max(we, st.done[NB - 1].value_or(-INF));
    }
    det.w_end = we;
    double cmax = -INF;
    for (const auto& [m, v] : comp_end) {
        cmax = std::max(cmax, v);
    }
    det.comp_end = cmax;
    det.t_w = t_w;
    det.end = end;
    det.wr_delay = wr_delay;
    det.busy_cyc = busy * in0_k_of(epi);  // CAL2 (DESIGN §2.72): the activation format's FPU power
    det.tiny_cyc = tiny_cyc;
    det.tiny_kcyc = tiny_kcyc;
    det.tiny_mv = tiny_mv;
    det.cores = pl.bbox.size();
    // TDP activity bytes: weight + activation DRAM reads, DRAM output writes; NoC bytes: the multicasts
    det.dram_bytes = sbe + (pl.out_l1 ? 0.0 : tot_out);
    det.noc_bytes = mc_bytes;
    return {end, busy, det};
}

// busy core-cycles per second / 1e9 (the contour's G): (compute x in0_k + k_dram_b / DRAM byte + k_noc_b / NoC byte) / T
// (DESIGN §1.8, §2.72; busy_cyc carries in0_k)
double activity(const Detail& det, double T) {
    return (det.busy_cyc + clk::k_dram_b() * det.dram_bytes + clk::k_noc_b() * det.noc_bytes) / (T * 1e3);
}

}  // namespace

std::tuple<double, double, Detail> simulate(const WeightLayout& w, const CostEpi& epi, Plan& pl, double f) {
    Sim s(w, epi, pl, f);
    return s.run();
}

// Lower bound (DESIGN §2.0 Search, §2.18 BSM): T0 = max(launch_floor, (T_LAUNCH_CYC + T_PRE_W_CYC) / F_MAX + max(first
// response + the busiest bank's bytes, comp_max / F_MAX)), comp_max the largest per-core cycle count of: a member's
// compute + packs, a rectangle's multicasts, a sender's page issue (DRAM) or landing (L1). Then the clock: T at the
// fixed point of the TDP contour (closed form when the contour is monotone, else 12 bisection steps).
double lower_bound(const WeightLayout& w, const CostEpi& epi, const Plan& pl) {
    const double f = C::F_MAX;
    const Geometry& die = geometry_ref(w);
    const auto [ch_b, bank_eff] = channel_rates(w, die, pl, f);
    double t_bank = 0;
    for (int b = 0; b < 8; ++b) {
        const double v = bank_eff[b] / (ch_b[b] * 1e3);
        t_bank = b == 0 ? v : std::max(t_bank, v);
    }
    const uint32_t NB = pl.NB, kb = pl.kb, m_r = pl.m_r, ks = pl.ks, KCB = pl.KCB;
    const bool spill = pl.spill;
    double comp_max = 0.0, busy = 0.0;
    const int64_t nwin = spill ? ceil_div(NB, KCB) : 0;
    for (const auto& m : pl.member_w_order) {
        const uint32_t wd = pl.member_w.at(m);
        uint32_t sbh, sbw;
        if (spill) {
            sbw = 1;
            for (auto d : hw::divisors(wd)) {
                if (d <= 8) {
                    sbw = std::max(sbw, d);
                }
            }
            sbh = 1;
            for (auto d : hw::divisors(m_r)) {
                if (d * sbw <= 8 && d <= sbw) {
                    sbh = std::max(sbh, d);
                }
            }
        } else {
            sbh = m_r;
            sbw = wd;
        }
        double cyc = double(int64_t(NB) * kb * m_r * wd) *
                         hw::mm_pair_cycles(pl.th, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w)) +
                     NB * C::C_BLK_NOC;
        // (TINY16: the pack overlapped; full KCB windows: a lower bound for a shorter last window)
        cyc += double(nwin) * C::spill_pack_win(pl.th, m_r, wd, sbh, sbw,
                                                double(int64_t(KCB) * kb * sbh * sbw) *
                                                    hw::mm_pair_cycles(pl.th, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w)));
        comp_max = std::max(comp_max, cyc);
        busy += tiny_busy(w, pl.th, cyc, double(int64_t(NB) * kb * m_r * wd), clk::sub_class(sbh, sbw));  // (NAT14: as the estimate's)
        const auto bi = pl.member_of.at(m).second;
        if (!(ks > 1 && bi > 0)) {
            if (epi.bias) {  // NAT (as the output stage above)
                busy += m_r * wd * ((spill ? 0.0 : C::C_PACK_ACC) + C::C_COPY + C::C_BIAS_UNPACK) + C::C_COPY_PASS;
            } else {
                busy += m_r * wd * (spill ? C::C_COPY : C::C_PACK_BF16) + (spill ? C::C_COPY_PASS : C::C_PACK_BF16_PASS);
            }
        }
    }
    const uint32_t Ga = pl.Ga, nchunk = pl.nchunk, act_tb = pl.act_tb;
    // FIT2b: L1 input's page landing per sender, the estimate's l1_page_cyc term (its ejection share is >= it, so the
    // bound stays below the estimate)
    const std::map<Core, double> l1pg =
        !pl.in_l1 ? std::map<Core, double>{} : (pl.l1pg ? *pl.l1pg : l1_page_calc(die, pl));
    for (const auto& g : pl.agroups) {
        std::vector<double> own(g.S, 0.0);
        for (int ri = 0; ri < int(g.rects.size()); ++ri) {
            const auto& rect = g.rects[ri];
            double Hh = INF;
            for (const auto& sd : g.senders) {
                Hh = std::min(Hh, mc_hops(die, sd, rect.noc0, pl.noc_a));
            }
            const double D = double(rect.cores.size());
            double tot = 0.0;
            for (uint32_t ci = 0; ci < nchunk; ++ci) {
                const int64_t nbytes = int64_t(std::min<uint32_t>(Ga, NB - ci * Ga)) * m_r * kb * act_tb;
                const bool solo = rect.cores.size() == 1 &&
                                  std::find(g.senders.begin(), g.senders.end(), rect.cores[0]) != g.senders.end();
                // PRV-1 (DESIGN §2.42): the estimate's multicast (mc_send / mc_cost) less its factors kf x k_same,
                // each >= 1, so this term never exceeds the estimate's. It was x MC_RECV_SLOW, which the estimate
                // no longer applies (it cancels on rings and RES_LINKED drops it).
                tot += solo ? 0.0 : C::mc_linked_cyc(nbytes, Hh, D);
                if (ri == 0) {
                    if (!pl.in_l1) {  // PAGE_NOC
                        const int64_t rows_ = int64_t(std::min<uint32_t>(Ga, NB - ci * Ga)) * g.m_valid;
                        // (as the sim's act_reqs_row: KT8 runs or tiles; KRN RD1_SPLIT on NoC1: <= 1 KiB commands)
                        const bool sp_ = rd1_split() && pl.noc_a == 1;
                        const double cf_ = C::C_PG_ISSUE_DRAM;
                        const double pr_ = double(rd1_pieces(double(std::min<uint32_t>(kb, w.kr)) * act_tb));
                        const double pt_ = double(rd1_pieces(double(act_tb)));
                        const double rq_ = w.kt8 ? double(ceil_div(kb, w.kr)) * (sp_ ? rd1_iss(pr_, cf_) : 1.0)
                                                 : double(kb) * (sp_ ? rd1_iss(pt_, cf_) : 1.0);
                        const double req_ = double(rows_) * rq_;
                        own[ci % g.S] += double(req_) * C::C_PG_ISSUE_DRAM + double(rows_) * C::C_ROW_ISSUE;
                    } else {
                        own[ci % g.S] += double(int64_t(std::min<uint32_t>(Ga, NB - ci * Ga)) * g.m_valid * kb) *
                                         l1pg.at(g.senders[ci % g.S]);
                    }
                }
            }
            comp_max = std::max(comp_max, tot);
        }
        for (double v : own) {
            comp_max = std::max(comp_max, v);
        }
    }
    const double base = (C::T_LAUNCH_CYC + C::T_PRE_W_CYC) / (f * 1e3);  // cycles at F_MAX: the least time they take
    const double disp = launch_floor(pl, f);
    // 1.3 us, the old L_DRAM_US (CATALOG DRM-13), used only for a plan without readers; else the zero-hop lat_read of
    // the smallest piece (a floor on every first response)
    double l_dram = 1.3;
    if (!pl.readers.empty()) {  // WLAT_NOC
        double mp = INF;
        for (const auto& r : pl.readers) {
            mp = std::min(mp, std::min(r.piece, double(r.blk)));
        }
        l_dram = noc::lat_read(0, {0, 0}, {0, 0}, mp, true) / (f * 1e3);
    }
    const double T0 = std::max(disp, base + std::max(l_dram + t_bank, comp_max / (f * 1e3)));
    int64_t ob = 0;
    for (const auto& g : pl.agroups) {
        for (const auto& mm : g.members) {
            const auto [gidx, bi] = pl.member_of.at(mm);
            if (ks > 1 && bi > 0) {
                continue;
            }
            int64_t cols = 0;
            for (uint32_t n = 0; n < pl.member_w.at(mm); ++n) {
                if (pl.lay.groups[gidx].strip.c0 + n < w.Nt) {
                    ++cols;
                }
            }
            ob += g.m_valid * cols;
        }
    }
    const double out_b = double(ob * pl.th * 64) * hw::out_scale(epi.act, epi.odt);
    double sbe = 0;
    for (double v : bank_eff) {
        sbe += v;
    }
    const double dram_b = sbe + (pl.out_l1 ? 0.0 : out_b);
    double noc_b = 0.0;
    for (const auto& g : pl.agroups) {
        noc_b += double(int64_t(g.rects.size()) * NB * m_r * kb * pl.act_tb);
    }
    const double busy_k = busy * in0_k_of(epi);  // (its own statement: no contraction with the sum below)
    const double act = busy_k + clk::k_dram_b() * dram_b + clk::k_noc_b() * noc_b;
    const bool d16 = !hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: a bf16 Dst's own contour
    const std::string wdt = dtype_name(w), fid = fid_name(w.fidelity);
    // PSF step 4 (DESIGN.md 2.36): the clock's fixed point in closed form (the bound is a max of a + b / f terms)
    if (const auto& cv = clk::curve_cached(wdt, fid, d16); cv.monotone) {
        return clk::fixed_clock(
                   [&](double f) {
                       return f == C::F_MAX ? T0 : std::max(disp, base + std::max(l_dram + t_bank, comp_max / (f * 1e3)));
                   },
                   act, cv)
            .second;
    }
    auto h = [&](double T) {
        return std::max(
            disp, base + std::max(l_dram + t_bank, comp_max / (clk::clock(wdt, fid, act / (T * 1e3), d16) * 1e3)));
    };
    double hi = h(T0);
    if (hi <= T0) {
        return T0;
    }
    double lo = T0;
    // bisection on T: h(T) falls as T grows (activity falls, clock rises); 12 steps is a resolution choice
    for (int i = 0; i < 12; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (h(mid) > mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// The empty program's traced period with the plan's cores and CBs (BSM fit, constants in cost_bands_internal.hpp), less
// the replay share that DISP_E includes; a call is never priced below it.
namespace {
// the empty program's traced period (us at 1.35 GHz) with n cores and ncb CBs, the replay share excluded
double empty_period_us(double n, uint32_t ncb) {
    // PRV-8 (DESIGN §2.42): through the measured points (1 / 32 / 110 cores), linear between, the last segment beyond
    auto pw = [&](const std::array<double, 3>& y) {
        return n <= C::DISP_N[1] ? y[0] + (y[1] - y[0]) * (n - C::DISP_N[0]) / (C::DISP_N[1] - C::DISP_N[0])
                                 : y[1] + (y[2] - y[1]) * (n - C::DISP_N[1]) / (C::DISP_N[2] - C::DISP_N[1]);
    };
    return pw(C::DISP_E) + double(ncb) * pw(C::DISP_CB) - C::REPLAY_US / 10.0;
}
uint32_t plan_ncb(const Plan& pl, std::optional<uint32_t> ncb_) {
    return ncb_.value_or(4 + (pl.ks > 1 ? 1 : 0));  // cb_in0, cb_in1, cb_out, cb_part (+ cb_recv)
}
}  // namespace

double launch_floor(const Plan& pl, double f, std::optional<uint32_t> ncb_) {
    return noc::at_clock_us(empty_period_us(double(pl.bbox.size()), plan_ncb(pl, ncb_)), 0.0, f);
}

// TINY6 (DESIGN.md 2.78 (c); ported by TINY11, §2.97): the launch's per-core work on the call's critical path. The empty
// program's traced period grows with its cores and CBs (BSM's measured points: the per-core CB / semaphore / launch
// configuration and the per-core completion), and in a trace that growth is not hidden behind the previous program: it
// adds to a working program's span as it does to the empty one's (the 1D / 2D periods' per-core overhead OVH_B is the
// same mechanism). The n-independent part (the dispatcher's own commands) overlaps the previous program, as before.
// Measured (Galaxy 295372, a09u14, traced, unprofiled; kernels equal in cycles under the profiler, TINY5): per call
// at 10 / 100 calls per trace, 8-row M 33 K 256 N 256 P1c1k1 (8 cores) 5.25 / 4.98 us vs P1c1k2 (90 cores, 5 CBs) 5.47
// / 5.18; M 9 K 512 N 256 bf8 P1c1k1 3.95 / 3.72 vs P1c1k4 (80 cores) 4.25 / 3.97. This term: the plan's empty
// period less the same CBs' on one core (>= 0), at the clock f. No new constant. Debug hook BANDS_LCORE=0: without it
double launch_cores_us(const Plan& pl, double f, std::optional<uint32_t> ncb_) {
    if (hw::bands_head_scope() || debug::get_or("BANDS_LCORE", "") == "0") {  // (TINY12: not in the BANDS walk)
        return 0.0;
    }
    const uint32_t ncb = plan_ncb(pl, ncb_);
    const double d = empty_period_us(double(pl.bbox.size()), ncb) - empty_period_us(1.0, ncb);
    return d > 0.0 ? noc::at_clock_us(d, 0.0, f) : 0.0;
}

dispatch::Terms dispatch_terms_bands(const Plan& pl, double f, int64_t calls) {
    const int64_t n = cost1d::n_rects(pl.bbox);
    return dispatch::terms(n, n, f, calls);
}

// Launch gap + wstream preamble, AICLK cycles at f (BSM stamps, DESIGN §2.18 BSM)
double fixed_us(double f, std::optional<double> pre) {
    return (C::T_LAUNCH_CYC + pre.value_or(C::T_PRE_W_CYC)) / (f * 1e3);
}

std::pair<double, Detail> estimate_plan(const WeightLayout& w, const CostEpi& epi, Plan& pl) {
    const std::string wdt = dtype_name(w), fid = fid_name(w.fidelity);
    auto run = [&](double f) {
        auto [end, busy, det] = simulate(w, epi, pl, f);
        return std::make_pair(fixed_us(f) + end, det);
    };
    const bool d16 = !hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: a bf16 Dst's own contour
    auto act = [&](double T, const Detail& det, double) { return clk::clock(wdt, fid, activity(det, T), d16); };
    // f = clock(activity(T(f))): regula falsi from F_MAX, tolerance 1e-3 GHz (DESIGN §2.0 Clock); each run is one pass
    auto r = clk::solve_clock<Detail>(run, act, C::F_MAX, 1e-3);
    const double disp = launch_floor(pl, r.f);
    const double lcore = launch_cores_us(pl, r.f);  // TINY6 (c): the launch's per-core work, on the critical path
    r.state.clk = r.f;
    r.state.Da = pl.Da;
    r.state.NB = pl.NB;
    r.state.replay10 = dispatch_terms_bands(pl, r.f).replay10;  // FIT-3b: reported for the scorer
    r.state.nchunk = pl.nchunk;
    r.state.Ga = pl.Ga;
    for (const auto& g : pl.agroups) {
        r.state.S.push_back(g.S);
    }
    return {std::max(r.T + lcore, disp), r.state};
}

}  // namespace ttnn::experimental::prim::automatmul::cost
