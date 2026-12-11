// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _cost_bands.simulate / lower_bound / estimate_plan (the engine model), default switches only (see
// cost_bands.hpp). The Python closures become members of Sim; their lazy, recursive evaluation order is kept (it decides
// what a look-ahead sees: a compute not simulated yet reads as None).

#include "cost_bands.hpp"
#include "cost1d.hpp"  // n_rects
#include "cost_bands_internal.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../amm_hw.hpp"
#include "clock.hpp"
#include "../amm_debug.hpp"
#include <set>
#include <functional>

namespace ttnn::experimental::prim::automatmul::cost {



namespace {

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
                    col = ((col % perm) << 3) + col / perm;
                }
                const int64_t u = mt0 + r;
                const int64_t page = (half32 ? (u >> 1) : u) * Nt_out + col;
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
    double cpage = 0, lat = 0, cpg = 0;
    std::optional<uint32_t> ring_c;
    uint32_t kt8 = 0, kr = 0;
    std::map<Core, std::array<double, 3>> pg_terms;
    double mc_bytes = 0;
    double busy = 0;

    Sim(const WeightLayout& w_, const CostEpi& e_, Plan& pl_, double f_) :
        w(w_), epi(e_), pl(pl_), die(geometry_ref(w_)), f(f_), fk(f_ * 1e3) {}

    double us(double cyc) const { return cyc / fk; }

    opt popt(const Core& core, int64_t j) {
        if (j < 0) {
            return 0.0;
        }
        const int64_t idx = j * Ga + std::min<int64_t>(Ga, int64_t(NB) - j * Ga) - 1;
        return pop.at(rep_of.at(core))[idx];
    }

    double l_first(const Reader& r, bool start = false) {
        const auto& ep = (pl.noc_w == 0 ? noc::EP_NOC0 : noc::EP_NOC1)[r.bank];
        const double pc = std::min(r.piece, double(r.blk));
        const double l = noc::lat_read(pl.noc_w, die.ph(r.core), ep, pc, true, noc::c_iss("wstream"));
        const double chb = ch_b[r.bank] * 1e3 / fk;
        auto it = ub.find(r.bank);
        const double u = start ? 1.0 : (it != ub.end() ? it->second : 1.0);  // GLX WLAT_START: launch burst
        // ISR: each other reader's queued request is its own piece (a strip row when row-strided), not a 16 KB packet
        const double ra = pl.noc_w == 0 ? C::REQ_A_RD : C::REQ_A_CYC;
        const double wait = u * (double(nrd_bank[r.bank] - 1) * ra + (pcs_bank[r.bank] - pc) / chb);
        return us(l + wait);
    }

    std::array<double, 3> page_terms(const Core& s) {
        auto it = pg_terms.find(s);
        if (it != pg_terms.end()) {
            return it->second;
        }
        const int noc = pl.noc_a;
        const XY src = die.ph(s);
        const double pgb = act_tb;
        const double flit = double(noc::flits(pgb));
        double own = 0.0;
        if (noc == pl.noc_w) {
            auto ri = reader_of.find(s);
            if (ri != reader_of.end()) {
                own = std::min(rstate[ri->second].rate / fk, C::EP_B_PER_CLK * 0.9);
            }
        }
        const double ej = flit * C::EP_B_PER_CLK / (C::EP_B_PER_CLK - own);
        if (pl.in_l1) {
            double sum = 0;
            for (const auto& [c, d] : die.phys_order) {
                sum += noc::lat_read(noc, src, d, pgb, false, cpg);
            }
            const std::array<double, 3> r{ej, us(sum / double(die.phys_order.size())), 0.0};
            pg_terms[s] = r;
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
                first = wait;
            } else {
                wait = pcs.empty() ? 0.0 : u * pgb / chb;
                first = pcs.empty() ? 0.0 : u * *std::max_element(pcs.begin(), pcs.end()) / 2 / chb;
            }
            tb.push_back(pgb / chb + wait);
            lats.push_back(noc::lat_read(noc, src, doors[b], pgb, true, cpg) + first);
        }
        double xmax = 0.0;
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
                    Tb.push_back(u * ((pl.noc_w == 0 ? C::REQ_A_RD : C::REQ_A_CYC) + *std::max_element(pcs.begin(), pcs.end()) / (ch_b[b] * 1e3 / fk)));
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
        const std::array<double, 3> r{std::max(ej, mtb / 8), us(sl / 8), us(xmax)};
        pg_terms[s] = r;
        return r;
    }

    std::pair<double, double> mc_send(int gi, uint32_t ci, const Core& s, double t) {
        auto& gs = groups[gi];
        const auto& g = *gs.g;
        const uint32_t n = std::min<uint32_t>(Ga, NB - ci * Ga);
        const int64_t nbytes = int64_t(n) * m_r * kb * act_tb;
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
            const double slow = 1.0;
            double cy = (slow * double(nbytes) / 64.0 + C::MC_FIX + C::MC_HOP * Hh +
                         double(npk - 1) * (C::MC_LINK_FIX + C::MC_LINK_DEST * D) + 1 + C::MC_LINK_FIX +
                         C::MC_LINK_DEST * D);
            if (!riss.has_value()) {
                riss = t0_;
            }
            if (ring_c.has_value()) {
                cy /= C::MC_RECV_SLOW;
            }
            const double xs = 0.0;
            double slow_f = C::MC_RECV_SLOW;
            if (!ring_c.has_value()) {  // RES_LINKED
                slow_f = 1.0;
            }
            t = t0_ + us(slow_f * cy * kf * k_same) + xs;
            mc_runs[gi].emplace_back(t0_, t);
            mc_bytes += double(nbytes);
            res_free[rk] = t;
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

    double ring_issue(GState& gs, SndState& st, uint32_t j, double t) {
        const auto& g = *gs.g;
        const uint32_t nj = std::min<uint32_t>(Ga, NB - j * Ga);
        const int64_t rows = int64_t(nj) * g.m_valid;
        const int64_t req = rows * ((kt8 && !pl.in_l1) ? ceil_div(kb, kr) : int64_t(kb));
        const double t1 = t + us(double(req) * cpg + double(rows) * C::C_ROW_ISSUE);
        if (!pl.in_l1) {  // PAGE_NOC
            const auto [cl, lat_, xm] = page_terms(st.snd);
            const double ls = std::max(t + lat_, st.land);
            st.land = std::max(ls + us(double(rows * kb) * cl), t1 + lat_ + xm);
            pg_win[st.snd].push_back({ls, st.land, double(rows * kb)});
        } else {
            const double ls = std::max(t + lat, st.land);
            st.land = std::max(ls + us(double(rows * kb) * cpage), t1 + lat);
            pg_win[st.snd].push_back({ls, st.land, double(rows * kb)});
        }
        st.iss[j] = st.land;
        st.nxt = j + g.S;
        return t1;
    }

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
            done = std::max(mn + us(C::C_CRED_RET + C::C_CRED_RECV * double(nrecv)), mx + us(C::C_CRED_RET1));
        }
        auto xi = xcg.find(gi);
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
        if (nrecv > 0 && !pl.in_l1) {  // CRED_LAND
            const double w0 = *std::min_element(c_first.begin(), c_first.end()) + us(C::C_CRED_RET);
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
        t = std::max(t + us(C::C_RING_PRE - C::C_RING_POST), land_ci) + us(C::C_RING_POST);
        t = std::max(t, done + us(C::C_CRED_SEEN));
        const auto [te, riss] = mc_send(gi, ci, owner, t);
        SndState& st2 = sender_state(gs, owner);  // (mc_send may have run other groups; this group's states stay put)
        st2.left = te;
        gs.left = te;
        gs.chunk_arr[ci] = te + C::L_NOC_US;
        t = riss;
        t = read_ahead(gs, owner, st2, t, ci, true);  // RING_RA2
        st2.t = t;
        for (auto& o : gs.x) {
            if (o.snd != owner) {
                o.t = std::max(o.t, *gs.chunk_arr[ci]);
            }
        }
    }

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
        gs.chunk_arr[ci] = te + C::L_NOC_US;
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
        if (!r.partners.empty()) {  // FWD_SERIAL
            const uint32_t j = b / r.Gw;
            if (j > 0) {
                forward(si, j * r.Gw - 1);
                const double fe = rstate[si].fwd_end_c.at(j - 1);
                d = std::max(d, fe + us(C::C_RD1_16K * double(b - j * r.Gw + 1) * double(r.blk) / C::PKT));
            }
        }
        rstate[si].done[b] = d;
        return d;
    }

    // BSM (G4): a forward round's partners have their chunk once its bytes have crossed its busiest NoC0 link at that
    // link's share among the forward rounds of every reader that cross it at the same time (the readers' rounds of
    // the previous clock iteration; the first iteration prices the forward alone)
    std::vector<std::pair<Core, std::pair<std::set<std::pair<XY, XY>>, uint32_t>>> froutes;  // pl.readers order
    std::map<Core, std::vector<std::pair<uint32_t, std::pair<double, double>>>> fwd_now;
    double fwd_overlap_cyc(const Reader& r, uint32_t j, double t0, double nbytes) {
        if (froutes.empty()) {
            for (const auto& r2 : pl.readers) {
                if (!r2.partners.empty()) {
                    const XY src = die.ph(r2.core);
                    std::set<std::pair<XY, XY>> ls;
                    for (const auto& p : r2.partners) {
                        for (const auto& l : Geometry::path0(src, die.ph(p))) {
                            ls.insert(l);
                        }
                    }
                    froutes.emplace_back(r2.core, std::make_pair(std::move(ls), uint32_t(r2.partners.size())));
                }
            }
        }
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
            t = std::max(t, mp + C::L_NOC_US);
        }
        const double nbytes = double(int64_t(k1 - k0) * r.blk);
        st.fwd_start = t;
        double t_link = 0.0;  // FWD_LINK_SHARE off
        if (C::FWD_OVERLAP) {
            const double v = *st.fwd_start + us(fwd_overlap_cyc(r, k0 / Gw, *st.fwd_start, nbytes));
            t_link = v > t_link ? v : t_link;
        }
        for (const auto& p : r.partners) {
            t += us(C::FWD_CYC_16K * nbytes / C::PKT + 1 + C::UC_FIX);
            for (uint32_t bb = k0; bb < k1; ++bb) {
                // BSM: the partner has the chunk when its forward has crossed the shared column links
                w_av.at(p)[bb] = (t_link > t ? t_link : t) + C::L_NOC_US;
            }
        }
        st.fwd_end = t;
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
            double cy = (double(nbytes) / 64.0 + C::MC_FIX + C::MC_HOP * Hh +
                         double(npk - 1) * (C::MC_LINK_FIX + C::MC_LINK_DEST * D) + 1 + C::MC_LINK_FIX +
                         C::MC_LINK_DEST * D);
            if (ring_c.has_value()) {
                cy /= C::MC_RECV_SLOW;
            }
            const double slow_f = ring_c.has_value() ? C::MC_RECV_SLOW : 1.0;
            const double d = us(slow_f * cy * kf * k_same);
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
    const double pkt = double(C::PKT);
    // ---- compute, per member: windows of `step` blocks
    const uint32_t step = spill ? KCB : 1;
    const uint32_t nw = uint32_t(ceil_div(NB, step));
    std::map<uint32_t, double> blk_c, pack_c;
    for (const auto& [m, wd] : pl.member_w) {
        if (!blk_c.contains(wd)) {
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
            blk_c[wd] = double(int64_t(kb) * m_r * wd) * hw::mm_pair_cycles(th, sbh, sbw, w.fidelity, w.tb, kb) + C::C_BLK_NOC;
            pack_c[wd] = spill ? double(int64_t(m_r) * wd) * C::C_PACK_ACC : 0.0;
        }
    }
    // ---- weight chains, one per reader class
    wch.assign(rstate.size(), WCh{});
    for (size_t si = 0; si < rstate.size(); ++si) {
        const RState& st = rstate[si];
        const Reader& r = *st.r;
        WCh& c = wch[si];
        c.slots = r.D >= NB ? NB : r.D;
        c.inf = std::max<uint32_t>(1, std::min(c.slots, C::DEPTH));
        c.L = st.L1st;
        const double L0 = (st.L1st0.has_value() ? *st.L1st0 : st.L1st) + st.H0;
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
                const double fc = double(c.npart) * us(C::FWD_CYC_16K * nbytes / pkt + 1 + C::UC_FIX);
                double own = w_done(si, k1 - 1);
                if (j > 0) {
                    const double fe1 = c.fe[j - 1];
                    own = std::max({own, pf(st, x, nbytes), pf(st, fe1 + us(C::C_RD1_16K * blk / pkt), nbytes - blk),
                                    fe1 + us(C::C_RD1_16K * nbytes / pkt)});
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
        if (froutes.empty()) {
            for (const auto& r2 : pl.readers) {
                if (!r2.partners.empty()) {
                    const XY src = die.ph(r2.core);
                    std::set<std::pair<XY, XY>> ls;
                    for (const auto& p : r2.partners) {
                        for (const auto& l : Geometry::path0(src, die.ph(p))) {
                            ls.insert(l);
                        }
                    }
                    froutes.emplace_back(r2.core, std::make_pair(std::move(ls), uint32_t(r2.partners.size())));
                }
            }
        }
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
        for (int it = 0; it < 2; ++it) {
            auto nw_ = wl;
            for (size_t si = 0; si < rstate.size(); ++si) {
                WCh& c = wch[si];
                if (!c.fwd) {
                    continue;
                }
                const Core me = rstate[si].r->core;
                const std::set<std::pair<XY, XY>>* mine = nullptr;
                for (const auto& [cc, v] : froutes) {
                    if (cc == me) {
                        mine = &v.first;
                    }
                }
                for (uint32_t j = 0; j < c.J; ++j) {
                    const double B = rbytes(si, j);
                    const double t0 = c.fs[j], t1 = t0 + std::max(B / epr, wl[si][j]);
                    double worst = B;
                    if (mine != nullptr) {
                        for (const auto& l : *mine) {
                            double load = B;
                            for (const auto& [cc, v] : froutes) {
                                if (cc == me || !v.first.count(l)) {
                                    continue;
                                }
                                const auto so = cls_of(cc);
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
                const double lam = (wbar + 2 * C::L_NOC_US + double(c.Gw) * cbp) / per;
                for (uint32_t j = 1; j < c.J; ++j) {
                    const double g = c.fs[0] + double(j) * lam;
                    if (g > c.fs[j]) {
                        c.fe[j] += g - c.fs[j];
                        c.fs[j] = g;
                    }
                }
            }
            for (uint32_t j = 0; j < c.J; ++j) {
                c.pav[j] = std::max(c.fs[j] + wl[si][j], c.fe[j]) + C::L_NOC_US;
            }
        }
    }
    // ---- activation chunks, one line per group
    ach.assign(groups.size(), ACh{});
    std::map<int, double> res_load;  // per multicast resource, the time one full chunk index takes on it
    std::vector<std::map<int, double>> g_res(groups.size());
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        g_res[size_t(gi)].clear();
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
            const int64_t req = rows * ((kt8 && !pl.in_l1) ? ceil_div(kb, kr) : int64_t(kb));
            const double I = us(double(req) * cpg + double(rows) * C::C_ROW_ISSUE);
            double lat_ = lat, cl = cpage, xm = 0.0;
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
        uint32_t nis = 0;
        for (uint32_t ci = 0; ci < nchunk && nis < C::ACT_AHEAD; ci += S, ++nis) {
            const auto q = chunk(ci, s0);
            const double t1 = t + q[0];
            if (ci == 0) {
                land0 = std::max(t + q[1] + q[2], t1 + q[1] + q[3]);
            }
            t = t1;
        }
        double start = std::max(t + us(C::C_RES_PRE - C::C_RES_POST), land0) + us(C::C_RES_POST);
        const int64_t nrecv = int64_t(g.members.size()) - 1;
        if (ring_c.has_value()) {
            start = std::max(t + us(C::C_RING_PRE - C::C_RING_POST), land0) + us(C::C_RING_POST);
            if (nrecv > 0) {  // the first credits (no chunk before)
                const double v = us(C::C_MEMB_CRED);
                start = std::max(start, std::max(v + us(C::C_CRED_RET + C::C_CRED_RECV * double(nrecv)),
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
        a.A0 = std::max(start, wait) + mc0 + C::L_NOC_US;
        auto period = [&](uint32_t ci) {
            const uint32_t nj = std::min<uint32_t>(Ga, NB - ci * Ga);
            const Core& s = g.senders[ci % S];
            const auto q = chunk(ci, s);
            const auto [mc, riss] = mc_cost(gi, nj, s);
            double lam = mc + us(ring_c.has_value() ? C::C_RING_POST : C::C_RES_POST);  // the multicast after the last
            for (const auto& [rk, d] : g_res[size_t(gi)]) {
                lam = std::max(lam, res_load[rk] * double(nj) / double(std::min(Ga, NB)));  // its shared resource
            }
            lam = std::max(lam, q[2] / double(S));  // the senders' page landing
            if (S == 1) {  // the sender's loop: issue return, loop top, the next chunk's issue, pre
                lam = std::max(lam, riss + us(C::C_RING_TOP) + q[0] +
                                        us(ring_c.has_value() ? C::C_RING_PRE : C::C_RES_PRE));
            } else {  // every sender waits for each chunk's arrival
                lam = std::max(lam, mc + C::L_NOC_US + us(C::C_RING_TOP) +
                                        us(ring_c.has_value() ? C::C_RING_PRE : C::C_RES_PRE));
            }
            if (ring_c.has_value() && nrecv > 0) {  // the credits after the previous multicast
                lam = std::max(lam, mc + us(C::C_VALID_LAST + C::C_MEMB_CRED + C::C_CRED_RET1 + C::C_CRED_SEEN));
                lam = std::max(lam, mc + us(C::C_VALID_FIRST + C::C_MEMB_CRED + C::C_CRED_RET +
                                            C::C_CRED_RECV * double(nrecv) + C::C_CRED_SEEN));
            }
            return lam;
        };
        a.lam = nchunk > 1 ? period(1) : 0.0;
        a.lam_last = nchunk > 1 ? period(nchunk - 1) : 0.0;
    }
    // MC_STARVE: a group's chunk waits for its starving groups' chunk ci + ahead
    {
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
                        a.A0 = std::max(a.A0, a_at(hg, std::min<uint32_t>(ahead, nchunk - 1)) + a.mc_full + C::L_NOC_US);
                        a.lam = std::max(a.lam, ach[size_t(hg)].lam);
                    }
                }
            }
        }
    }
    // a member's compute end at window wl: the latest over its arrivals X_j (activation, weight) of X_j plus the
    // compute from window j to wl (taken at the lines' ends and break points), and its slot loop
    struct MInfo {
        size_t si;
        int gi;
        bool is_rd;
        double cb, cp;
        std::set<uint32_t> cand;
    };
    std::map<Core, MInfo> mi;
    for (const auto& m : members) {
        const size_t si = reader_of.at(m);
        const uint32_t wd = pl.member_w.at(m);
        MInfo x{si, member_grp.at(m), rstate[si].r->core == m, us(blk_c.at(wd)), us(pack_c.at(wd)), {0, nw - 1}};
        const WCh& c = wch[si];
        // the arrivals are steps (a chunk's blocks together; a forward round's blocks together): every step's first
        // window, and its last
        for (uint32_t b0 = 0; b0 < NB; b0 += Ga) {
            x.cand.insert(b0 / step);
            x.cand.insert((std::min(NB, b0 + Ga) - 1) / step);
        }
        if (c.fwd) {
            for (uint32_t b0 = 0; b0 < NB; b0 += c.Gw) {
                x.cand.insert(b0 / step);
                x.cand.insert((std::min(NB, b0 + c.Gw) - 1) / step);
            }
        }
        for (uint32_t b : c.brk) {
            x.cand.insert(std::min(nw - 1, b / step));
            if (b / step + 1 < nw) {
                x.cand.insert(b / step + 1);
            }
        }
        mi.emplace(m, std::move(x));
    }
    // ring: chunk ci (>= ring_c) also arrives after the group's compute of chunk ci - ring_c, its credit or its
    // senders' read-ahead, and its multicast (delta)
    std::vector<double> delta(groups.size(), 0.0);
    std::vector<std::vector<Core>> gmem(groups.size());
    for (const auto& m : members) {
        gmem[size_t(member_grp.at(m))].push_back(m);
    }
    int pass = 0;
    std::function<double(const Core&, uint32_t)> ce_at;
    std::function<double(int, uint32_t)> A;
    // P8: A at pass 1 memoised (it reads only a_at, the ring deltas and pass 0's compute ends, all fixed by then; the
    // MC_STARVE and ring terms called it again for every candidate window of every member)
    std::map<std::pair<int, uint32_t>, double> a1_memo;
    A = [&](int gi, uint32_t ci) -> double {
        if (pass == 1) {
            auto it = a1_memo.find({gi, ci});
            if (it != a1_memo.end()) {
                return it->second;
            }
        }
        const bool p1 = pass == 1;
        double a = a_at(gi, ci);
        if (pass == 1) {  // MC_STARVE: the multicast waits for its starving groups' chunk ci + ahead
            const uint32_t ahead = ring_c.has_value() ? *ring_c : nchunk;
            const auto& g = *groups[size_t(gi)].g;
            for (int ri = 0; ri < int(g.rects.size()); ++ri) {
                auto hi = mset.hp.find({gi, ri});
                if (hi == mset.hp.end()) {
                    continue;
                }
                for (int hg : hi->second) {
                    if (hg != gi) {
                        a = std::max(a, A(hg, std::min<uint32_t>(ci + ahead, nchunk - 1)) + ach[size_t(gi)].mc_full +
                                            C::L_NOC_US);
                    }
                }
            }
        }
        if (pass == 1 && ring_c.has_value() && ci >= *ring_c) {
            // chunk k (>= ring_c) after the compute of chunk k - ring_c; the chunks after k follow at the line's
            // period (the senders' issue / landing / multicast loop): the latest over the last ring_c chunks
            pass = 0;  // (the ring term: the first pass's compute)
            const uint32_t k0 = std::max<uint32_t>(*ring_c, ci >= *ring_c ? ci - std::min(ci - *ring_c, *ring_c) : ci);
            for (uint32_t k = k0; k <= ci; ++k) {
                const uint32_t lb = std::min(NB, (k - *ring_c + 1) * Ga) - 1;
                for (const auto& m : gmem[size_t(gi)]) {
                    a = std::max(a, ce_at(m, lb / step) + delta[size_t(gi)] + double(ci - k) * ach[size_t(gi)].lam);
                }
            }
            pass = 1;
        }
        if (p1) {
            a1_memo[{gi, ci}] = a;
        }
        return a;
    };
    std::map<std::pair<Core, uint32_t>, double> ce_memo;  // pass 0 values (the ring's second pass reads them)
    ce_at = [&](const Core& m, uint32_t wl) -> double {
        if (pass == 0) {
            auto it = ce_memo.find({m, wl});
            if (it != ce_memo.end()) {
                return it->second;
            }
        }
        const MInfo& x = mi.at(m);
        const WCh& c = wch[x.si];
        auto W = [&](uint32_t b) {
            if (!c.fwd) {
                return w_done(x.si, b);
            }
            const uint32_t j = b / c.Gw;
            return x.is_rd ? c.fe[j] : c.pav[j];
        };
        double ce = 0.0, ce0 = 0.0;
        auto at = [&](uint32_t j) {
            const uint32_t b1 = std::min(NB, (j + 1) * step);
            return std::max(pass == 1 ? 0.0 : a_at(x.gi, (b1 - 1) / Ga), W(b1 - 1));
        };
        auto upto = [&](uint32_t j) {  // compute from window j through window wl
            const uint32_t b1 = std::min(NB, (wl + 1) * step);
            return double(b1 - j * step) * x.cb + double(wl + 1 - j) * x.cp;
        };
        std::vector<uint32_t> js;
        for (uint32_t j : x.cand) {
            if (j <= wl) {
                js.push_back(j);
            }
        }
        js.push_back(wl);
        {  // the arrivals are steps (a forward round's blocks together, a chunk's blocks together): the latest of
           // X_j + the compute after it lies at a step's first window: the round's and the chunk's holding wl
            const uint32_t bl = std::min(NB, (wl + 1) * step) - 1;
            js.push_back(((bl / Ga) * Ga) / step);
            if (c.fwd) {
                js.push_back(((bl / c.Gw) * c.Gw) / step);
            }
        }
        for (uint32_t j : js) {
            const uint32_t b1 = std::min(NB, (j + 1) * step);
            double X = at(j);
            if (pass == 1) {
                X = std::max(X, A(x.gi, (b1 - 1) / Ga));
            }
            ce = std::max(ce, X + upto(j));
            if (j == 0) {
                ce0 = X + double(b1) * x.cb + x.cp;
            }
        }
        if (c.slots < NB && wl > 0) {  // the slots: block b's read waits for block b - slots' compute
            const double per = double(std::max<uint32_t>(1, c.slots / step));
            const double lam_s = (c.L + double(step) * x.cb + x.cp) / per;
            ce = std::max(ce, ce0 + double(wl) * lam_s);
        }
        if (pass == 0) {
            ce_memo[{m, wl}] = ce;
        }
        return ce;
    };
    // the ring loop when the activation paces it (compute right after each chunk): its period on the line
    if (ring_c.has_value() && *ring_c > 0) {
        for (int gi = 0; gi < int(groups.size()); ++gi) {
            const auto& g = *groups[size_t(gi)].g;
            const int64_t nrecv = int64_t(g.members.size()) - 1;
            const Core& s = g.senders[0];
            const uint32_t nj = std::min(Ga, NB);
            const int64_t rows = int64_t(nj) * g.m_valid;
            const int64_t req = rows * ((kt8 && !pl.in_l1) ? ceil_div(kb, kr) : int64_t(kb));
            double lat_ = lat, cl = cpage, xm = 0.0;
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
                cred = std::max(cred, us(std::max(C::C_CRED_RET1, C::C_CRED_RET + C::C_CRED_RECV * double(nrecv)) +
                                         C::C_CRED_SEEN));
            }
            auto xi = xcg.find(gi);
            if (xi != xcg.end() && nrecv > 0) {  // MC_XCRED: the credit waits out a multicast of a group sharing its
                                                 // resource that overlaps the credit window
                for (int gj : xi->second) {
                    cred = std::max(cred, ach[size_t(gj)].mc_full + us(C::C_CRED_RET1 + C::C_CRED_SEEN));
                }
            }
            delta[size_t(gi)] = std::max(cred, land) + ach[size_t(gi)].mc_full + C::L_NOC_US;
            double cbm = 0.0;
            for (const auto& m : gmem[size_t(gi)]) {
                cbm = std::max(cbm, mi.at(m).cb + mi.at(m).cp / double(step));
            }
            ACh& a = ach[size_t(gi)];
            const double lr = (double(nj) * cbm + delta[size_t(gi)]) / double(*ring_c);
            a.lam = std::max(a.lam, lr);
            a.lam_last = std::max(a.lam_last, lr);
        }
    }
    for (const auto& m : members) {
        ce_at(m, nw - 1);
    }
    if (ring_c.has_value()) {
        pass = 1;
    }
    for (const auto& m : members) {
        const uint32_t wd = pl.member_w.at(m);
        comp_end[m] = ce_at(m, nw - 1);
        busy += (double(NB) * blk_c.at(wd) + double(nw) * pack_c.at(wd)) * mult.at(m);
    }
    for (int gi = 0; gi < int(groups.size()); ++gi) {
        groups[size_t(gi)].chunk_arr[nchunk - 1] = A(gi, nchunk - 1);
    }
    pass = 0;
    for (size_t si = 0; si < rstate.size(); ++si) {
        const WCh& c = wch[si];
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
    const double t_link = link_load(die, pl) / (C::EP_B_PER_CLK * fk);
    double t_bank = 0;
    for (int b = 0; b < 8; ++b) {
        const double v = bank_eff[b] / (ch_b[b] * 1e3);
        t_bank = b == 0 ? v : std::max(t_bank, v);
    }
    const double stretch = t_bank > 0 ? std::max(1.0, t_link / t_bank) : 1.0;
    std::map<uint32_t, double> cyc_pair;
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
        return cyc_pair[wd] = hw::mm_pair_cycles(th, sbh, sbw, w.fidelity, w.tb, kb);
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
    lat = pl.in_l1 ? C::L_L1_US : C::L_PAGE_DRAM_US;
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
    for (const auto& k_ : res.xc) {  // MC_XCRED
        auto& s = xcg[k_.first];
        for (const auto& kk : res.xc) {
            if (kk.first != k_.first && res.res.at(kk) == res.res.at(k_)) {
                s.insert(kk.first);
            }
        }
    }
    const double cpage1 = pl.in_l1 ? C::C_PAGE_L1 : C::C_PAGE_DRAM;
    uint32_t n_conc = 0;
    for (const auto& gs : groups) {
        n_conc += gs.g->S;
    }
    const double c8 = pl.in_l1 ? C::C_PAGE_L1_8 : C::C_PAGE_DRAM_8;
    cpage = cpage1 + (c8 - cpage1) * double(int(std::min<uint32_t>(n_conc, 8)) - 1) / 7;
    if (Da < NB) {
        ring_c = Da / Ga;
    }
    kt8 = w.kt8;
    kr = w.kr;
    cpg = pl.in_l1 ? C::C_PG_ISSUE_L1 : C::C_PG_ISSUE_DRAM;

    if (!bands_sim()) {
        closed();
    } else {
    // ---- compute
    const uint32_t step = spill ? KCB : 1;
    std::map<uint32_t, double> blk_cyc, pack;
    for (const auto& [m, wd] : pl.member_w) {
        if (!blk_cyc.contains(wd)) {
            blk_cyc[wd] = double(int64_t(kb) * m_r * wd) * pair_cyc(wd) + C::C_BLK_NOC;
            pack[wd] = spill ? double(int64_t(m_r) * wd) * C::C_PACK_ACC : 0.0;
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
            busy += cyc * mult.at(m);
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
            bool ld = false;  // XCH_LOAD_T
            for (const auto& st : rstate) {
                if (!st.done[NB - 1].has_value() || *st.done[NB - 1] > comp_end.at(m)) {
                    ld = true;
                    break;
                }
            }
            const double t = comp_end.at(m) + us(xch_cycles(double(int64_t(m_r) * wd * th * 32 * 4), ld));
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
            const double d = us(W * (wpt * C::REQ_A_CYC + (out_tb + zb) / (ch_b[b] * 1e3 / fk)));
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
        t_w = tot_out / (C::BW_W_L1 * fk);
    } else {
        // BSM2: the write phase on its routes: the busiest resource (a link of a page's route on noc_a, or its bank's
        // door) passes one 2 KB page per WR_DOOR_CYC once the path backs up (replaces BW_W_DRAM's aggregate cap)
        const double mx = write_load_max(w, epi, pl, die);
        // PWR (2.33 round 16): pages of the output's tile size, each WR_DOOR_CYC x wr_page_scale (per page, not per byte)
        const double otb = double(pl.th * 64) * hw::out_scale(epi.act, epi.odt);
        t_w = us(mx / otb * C::WR_DOOR_CYC * noc::wr_page_scale(otb));
    }
    const double lwr = pl.out_l1 ? C::L_L1_US : C::L_WR_US;
    for (const auto& [m, t] : out_starts) {
        const double iss =
            nt.at(m) ? us(C::C_WPAGE0 + C::C_WPAGE * double(std::max<int64_t>(wpt * nt.at(m) - 1, 0))) : 0.0;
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
    det.busy_cyc = busy;
    det.cores = pl.bbox.size();
    det.dram_bytes = sbe + (pl.out_l1 ? 0.0 : tot_out);
    det.noc_bytes = mc_bytes;
    return {end, busy, det};
}

double activity(const Detail& det, double T) {
    return (det.busy_cyc + C::DRAM_CYC_PER_B * det.dram_bytes + C::NOC_CYC_PER_B * det.noc_bytes) / (T * 1e3);
}

}  // namespace

std::tuple<double, double, Detail> simulate(const WeightLayout& w, const CostEpi& epi, Plan& pl, double f) {
    Sim s(w, epi, pl, f);
    return s.run();
}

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
        double cyc = double(int64_t(NB) * kb * m_r * wd) * hw::mm_pair_cycles(pl.th, sbh, sbw, w.fidelity, w.tb, kb) +
                     NB * C::C_BLK_NOC;
        cyc += double(nwin * m_r * wd) * C::C_PACK_ACC;
        comp_max = std::max(comp_max, cyc);
        busy += cyc;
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
    uint32_t n_conc = 0;
    for (const auto& g : pl.agroups) {
        n_conc += g.S;
    }
    const double cp1 = pl.in_l1 ? C::C_PAGE_L1 : C::C_PAGE_DRAM;
    const double cp8 = pl.in_l1 ? C::C_PAGE_L1_8 : C::C_PAGE_DRAM_8;
    const double cpage = cp1 + (cp8 - cp1) * double(int(std::min<uint32_t>(n_conc, 8)) - 1) / 7;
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
                const int64_t npk = std::max<int64_t>(1, ceil_div(nbytes, C::PKT));
                const bool solo = rect.cores.size() == 1 &&
                                  std::find(g.senders.begin(), g.senders.end(), rect.cores[0]) != g.senders.end();
                tot += solo ? 0.0
                            : C::MC_RECV_SLOW * (double(nbytes) / 64.0 + C::MC_FIX + C::MC_HOP * Hh +
                                                 double(npk) * (C::MC_LINK_FIX + C::MC_LINK_DEST * D) + 1);
                if (ri == 0) {
                    if (!pl.in_l1) {  // PAGE_NOC
                        const int64_t rows_ = int64_t(std::min<uint32_t>(Ga, NB - ci * Ga)) * g.m_valid;
                        const int64_t req_ = rows_ * ((w.kt8 && !pl.in_l1) ? ceil_div(kb, w.kr) : int64_t(kb));
                        own[ci % g.S] += double(req_) * C::C_PG_ISSUE_DRAM + double(rows_) * C::C_ROW_ISSUE;
                    } else {
                        own[ci % g.S] += double(int64_t(std::min<uint32_t>(Ga, NB - ci * Ga)) * g.m_valid * kb) * cpage;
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
    const double disp = launch_floor(pl);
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
    const double act = busy + C::DRAM_CYC_PER_B * dram_b + C::NOC_CYC_PER_B * noc_b;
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

double launch_floor(const Plan& pl, std::optional<uint32_t> ncb_) {
    const double n = double(pl.bbox.size());
    const uint32_t ncb = ncb_.value_or(4 + (pl.ks > 1 ? 1 : 0));  // cb_in0, cb_in1, cb_out, cb_part (+ cb_recv)
    return C::DISP_E0 + C::DISP_E1 * n + double(ncb) * (C::DISP_CB0 + C::DISP_CB1 * n) - C::REPLAY_US / 10.0;
}

dispatch::Terms dispatch_terms_bands(const Plan& pl, double f, int64_t calls) {
    const int64_t n = cost1d::n_rects(pl.bbox);
    return dispatch::terms(n, n, f, calls);
}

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
    auto r = clk::solve_clock<Detail>(run, act, C::F_MAX, 1e-3);
    const double disp = launch_floor(pl);
    r.state.clk = r.f;
    r.state.Da = pl.Da;
    r.state.NB = pl.NB;
    r.state.nchunk = pl.nchunk;
    r.state.Ga = pl.Ga;
    for (const auto& g : pl.agroups) {
        r.state.S.push_back(g.S);
    }
    return {std::max(r.T, disp), r.state};
}

}  // namespace ttnn::experimental::prim::automatmul::cost
