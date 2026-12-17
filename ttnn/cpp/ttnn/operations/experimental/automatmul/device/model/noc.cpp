// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _noc.py (closed forms, routes, head-of-line, shares, link sharing). Floating-point expressions keep the
// Python's operation order; parity: cpp-op/parity (noc trace replay).
// The parity gate is retired with _pyref (DESIGN §2.34); the operation order is kept so prices stay bit-identical.
// What each function prices, its structure (sums along a path, minima / shares over resources), units (AICLK cycles,
// bytes, B/clk) and the source of every constant: noc.hpp. The clock enters only through ch_bclk(f) (the GDDR channel
// on its own clock) and eth_stream_times' f; the callers solve the clock (clock.hpp). DESIGN §2.18 (N1-N16), §2.32 CMO
// round 4 (the door read model), §2.33 round 16 (the write door), §2.36 / §2.39 (exact fast forms of the solvers).

#include "noc.hpp"
#include "../amm_debug.hpp"
#include <vector>
#include <tuple>
#include <map>
#include <mutex>
#include <deque>

// The cost model must round exactly as the Python reference does: no fused multiply-add contraction (x86-64-v3 has
// FMA, and clang contracts a * b + c within an expression by default). CMake also passes -ffp-contract=off for the
// model sources (GCC ignores this pragma).
#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace ttnn::experimental::prim::automatmul::noc {

namespace {

int pmod(int a, int m) { return ((a % m) + m) % m; }

constexpr double INF = std::numeric_limits<double>::infinity();

// a small insertion-ordered map (Python dict semantics for iteration order)
template <typename K, typename V>
struct OMap {
    std::vector<std::pair<K, V>> items;
    std::map<K, size_t> index;
    V& operator[](const K& k) {
        auto it = index.find(k);
        if (it != index.end()) {
            return items[it->second].second;
        }
        index[k] = items.size();
        items.emplace_back(k, V{});
        return items.back().second;
    }
    bool contains(const K& k) const { return index.contains(k); }
    size_t size() const { return items.size(); }
};

}  // namespace

// RISC issue cycles per request of each kernel's compiled issue loop (one CMD_CTRL poll + register writes + loop body).
// Measured: N1 disassembly (fp_model/n1/isa_loops) against in-situ zones: astream_out DRAM page 34.2 (24 instructions +
// poll stall + bank-wrap branch; MEAS_dm s18.1), L1 page 32.0 (poll floor; s18.1), mm2d in0 sender 34 (W7 C_ISS0_PG),
// tt-metal in0 reader 36 (W7b), mm2d in1 strip-row request 35.2 (W8 zone 2535 / 72), lab 34, dm_read 70 (two runtime
// hardware divides; MEAS_dm s4 69-71), wstream 16 KB piece 34. DESIGN §2.18 N1 "Issue cost per request".
double c_iss(const std::string& kernel) {
    static const std::map<std::string, double> m{{"astream_dram", 34.2}, {"astream_l1", 32.0}, {"in0_amm", 34.0},
                                                 {"in0_tt", 36.0},       {"in1_row", 35.2},   {"lab", 34.0},
                                                 {"dm_read", 70.0},      {"wstream", 34.0}};
    return m.at(kernel);
}

double ch_bclk(double f_ghz) { return CH_GBPS / f_ghz; }

// Harvest: the given physical columns, else the east-anchor rule (anchor 6: 7, 14, 16 missing; anchor 7: 14, 15, 16),
// the inference HRV found wrong on some dies (callers pass the probed columns). DESIGN §1.9, §2.26 HRV.
Die::Die(std::optional<std::vector<int>> px, int east_anchor, int gx_, int gy_) : gy(gy_) {
    if (px.has_value()) {
        phys_x = *px;
    } else {
        std::set<int> miss;
        if (east_anchor == 6) {
            miss = {7, 14, 16};
        } else if (east_anchor == 7) {
            miss = {14, 15, 16};
        }
        for (int c : PHYS_TENSIX_COLS) {
            if (!miss.contains(c) && static_cast<int>(phys_x.size()) < gx_) {
                phys_x.push_back(c);
            }
        }
    }
    gx = phys_x.size();
}

// Torus hop count in dimension order: NoC0 forward (+x, +y), NoC1 backward (-y, -x). Spec: ISA RoutingPaths.md.
int hops(int noc, XY src, XY dst) {
    if (noc == 0) {
        return pmod(dst.first - src.first, GX) + pmod(dst.second - src.second, GY);
    }
    return pmod(src.first - dst.first, GX) + pmod(src.second - dst.second, GY);
}

Route route(int noc, XY src, XY dst) {
    Route out{Link::inj(noc, src)};
    int x = src.first, y = src.second;
    if (noc == 0) {
        while (x != dst.first) {
            const int nx = pmod(x + 1, GX);
            out.push_back(Link::hop(0, {x, y}, {nx, y}));
            x = nx;
        }
        while (y != dst.second) {
            const int ny = pmod(y + 1, GY);
            out.push_back(Link::hop(0, {x, y}, {x, ny}));
            y = ny;
        }
    } else {
        while (y != dst.second) {
            const int ny = pmod(y - 1, GY);
            out.push_back(Link::hop(1, {x, y}, {x, ny}));
            y = ny;
        }
        while (x != dst.first) {
            const int nx = pmod(x - 1, GX);
            out.push_back(Link::hop(1, {x, y}, {nx, y}));
            x = nx;
        }
    }
    out.push_back(Link::ej(noc, dst));
    return out;
}

std::vector<int> req_dateline(int noc, const Route& rt) {
    std::vector<int> out;
    int d = 0, dim = -1;
    for (const auto& l : rt) {
        if (l.kind == Link::Hop && l.noc == noc) {
            const int ldim = l.a.second == l.b.second ? 0 : 1;
            if (ldim != dim) {
                d = 0;
                dim = ldim;
            }
            const int a = ldim == 0 ? l.a.first : l.a.second;
            const int b = ldim == 0 ? l.b.first : l.b.second;
            if ((noc == 0 && b < a) || (noc == 1 && b > a)) {
                d = 1;
            }
        }
        out.push_back(d);
    }
    return out;
}

namespace {

bool hop_into(const Link& l, int noc, XY d) { return l.kind == Link::Hop && l.noc == noc && l.b == d; }

}  // namespace

std::vector<std::pair<int, XY>> req_crossings(int noc, const std::vector<std::pair<XY, XY>>& flows) {
    std::vector<Route> rts;
    std::vector<std::vector<int>> dls;
    for (const auto& [a, d] : flows) {
        rts.push_back(route(noc, a, d));
        dls.push_back(req_dateline(noc, rts.back()));
    }
    OMap<XY, std::set<std::pair<Link, int>>> into;
    for (size_t i = 0; i < flows.size(); ++i) {
        const auto& rt = rts[i];
        into[flows[i].second].insert({rt[rt.size() - 2], dls[i][rt.size() - 2]});
    }
    std::set<std::pair<int, XY>> out;
    for (size_t i = 0; i < flows.size(); ++i) {
        const XY d = flows[i].second;
        for (const auto& [d2, links] : into.items) {
            if (d2 == d) {
                continue;
            }
            for (size_t k = 0; k < rts[i].size(); ++k) {
                const auto& l = rts[i][k];
                if (hop_into(l, noc, d2)) {
                    if (links.contains({l, dls[i][k]})) {
                        out.insert({static_cast<int>(i), d2});
                    }
                    break;
                }
            }
        }
    }
    return {out.begin(), out.end()};
}

std::map<XY, int> assign_vcs(int noc, const std::vector<std::pair<XY, XY>>& flows, int nvc) {
    std::set<XY> dset;
    for (const auto& f : flows) {
        dset.insert(f.second);
    }
    const std::vector<XY> doors(dset.begin(), dset.end());
    std::map<std::pair<XY, XY>, int> w;
    for (const auto& [i, d2] : req_crossings(noc, flows)) {
        const XY d1 = flows[i].second;
        w[{std::min(d1, d2), std::max(d1, d2)}] += 1;
    }
    double best = INF;
    std::optional<std::map<XY, int>> best_col;
    std::vector<std::pair<XY, int>> col;  // insertion order
    std::function<void(size_t, int)> go = [&](size_t k, int cost) {
        if (cost >= best) {
            return;
        }
        if (k == doors.size()) {
            best = cost;
            best_col = std::map<XY, int>(col.begin(), col.end());
            return;
        }
        const XY d = doors[k];
        for (int v = 0; v < std::min<int>(nvc, k + 1); ++v) {
            int add = 0;
            for (const auto& [e, ve] : col) {
                if (ve == v) {
                    auto it = w.find({std::min(d, e), std::max(d, e)});
                    add += it != w.end() ? it->second : 0;
                }
            }
            col.emplace_back(d, v);
            go(k + 1, cost + add);
            col.pop_back();
        }
    };
    go(0, 0);
    if (best_col.has_value() && !best_col->empty()) {
        return *best_col;
    }
    std::map<XY, int> z;
    for (const auto& d : doors) {
        z[d] = 0;
    }
    return z;
}

std::map<int, double> hol_waits(
    int noc,
    const std::vector<std::pair<XY, XY>>& flows,
    const std::vector<int>& vcs,
    const std::vector<double>& outstanding,
    const std::map<XY, double>& piece_cyc,
    double acc,
    bool mutual,
    bool merge) {
    std::vector<Route> rts;
    std::vector<std::vector<int>> dls;
    for (const auto& [a, d] : flows) {
        rts.push_back(route(noc, a, d));
        dls.push_back(req_dateline(noc, rts.back()));
    }
    std::map<XY, std::vector<int>> byd;
    for (size_t i = 0; i < flows.size(); ++i) {
        byd[flows[i].second].push_back(i);
    }
    const auto crossings = req_crossings(noc, flows);
    std::map<int, std::vector<XY>> cross;
    std::set<std::pair<XY, XY>> pairs;
    for (const auto& [i, d2] : crossings) {
        cross[i].push_back(d2);
        pairs.insert({flows[i].second, d2});
    }
    std::map<int, double> out;
    for (const auto& [i, ds] : cross) {
        const XY di = flows[i].second;
        double t = 0.0;
        for (const auto& d2 : ds) {
            if (!mutual && pairs.contains({d2, di})) {
                continue;
            }
            size_t k_in = 0;
            while (!hop_into(rts[i][k_in], noc, d2)) {
                ++k_in;
            }
            const Link l_in = rts[i][k_in];
            const int dl_in = dls[i][k_in];
            const auto& js = byd.at(d2);
            double sum_out = 0.0;
            int nq = 0;
            for (int j : js) {
                const size_t n = rts[j].size();
                if (vcs[j] == vcs[i] && n > 1 && rts[j][n - 2] == l_in && dls[j][n - 2] == dl_in) {
                    sum_out += outstanding[j];
                    ++nq;
                }
            }
            double back = sum_out - acc * nq / static_cast<double>(js.size());
            if (merge) {
                back = std::min(back, outstanding[i]);
            }
            if (back > 0) {
                t += back * piece_cyc.at(d2);
            }
        }
        if (t != 0.0) {
            out[i] = t;
        }
    }
    return out;
}

std::vector<double> rr_shares(int noc, const std::vector<XY>& srcs, XY door) {
    struct Key {
        bool inj;
        Link link;
        int dl;
        auto operator<=>(const Key&) const = default;
    };
    std::vector<std::vector<Key>> paths;
    for (const auto& s : srcs) {
        const auto rt = route(noc, s, door);
        const auto dl = req_dateline(noc, rt);
        std::vector<Key> p;
        for (int k = static_cast<int>(rt.size()) - 2; k >= 0; --k) {  // reversed, without the eject link
            if (rt[k].kind == Link::Inject) {
                p.push_back(Key{true, Link::inj(0, rt[k].a), 0});
            } else {
                p.push_back(Key{false, rt[k], dl[k]});
            }
        }
        paths.push_back(std::move(p));
    }
    std::vector<double> share(srcs.size(), 0.0);
    std::function<void(const std::vector<int>&, size_t, double)> split = [&](const std::vector<int>& members,
                                                                             size_t depth, double s) {
        std::vector<std::pair<Key, std::vector<int>>> groups;
        for (int i : members) {
            const Key& k = paths[i][depth];
            auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == k; });
            if (it == groups.end()) {
                groups.push_back({k, {i}});
            } else {
                it->second.push_back(i);
            }
        }
        for (const auto& [key, g] : groups) {
            if (key.inj) {
                for (int i : g) {
                    share[i] += s / groups.size() / g.size();
                }
            } else {
                split(g, depth + 1, s / groups.size());
            }
        }
    };
    std::vector<int> all(srcs.size());
    std::iota(all.begin(), all.end(), 0);
    split(all, 0, 1.0);
    return share;
}

std::vector<double> door_share(double rate_bclk, const std::vector<DoorFlow>& flows, double acc) {
    (void)acc;
    if (flows.empty()) {
        return {};
    }
    std::vector<double> svc;
    for (const auto& f : flows) {
        svc.push_back(REQ_A + f.nbytes / rate_bclk);
    }
    OMap<std::string, std::vector<int>> by;
    for (size_t i = 0; i < flows.size(); ++i) {
        by[flows[i].input].push_back(i);
    }
    auto take = [&](const std::vector<int>& g, double W) {
        double s = 0;
        for (int i : g) {
            const auto& f = flows[i];
            s += std::min(f.cap.value_or(INF), f.out * f.nbytes / std::max(1.0, W + f.hw + svc[i]));
        }
        return s;
    };
    double nb = 0, nt = 0;
    for (size_t i = 0; i < flows.size(); ++i) {
        nb += flows[i].out * flows[i].nbytes;
    }
    for (size_t i = 0; i < flows.size(); ++i) {
        nt += flows[i].out * svc[i];
    }
    const double door = nt != 0 ? nb / nt : rate_bclk;
    std::map<std::string, double> share;
    for (const auto& [p, g] : by.items) {
        share[p] = door / by.size();
    }
    if (by.size() == 2) {
        const auto& p1 = by.items[0].first;
        const auto& p2 = by.items[1].first;
        const double m1 = take(by.items[0].second, 0.0), m2 = take(by.items[1].second, 0.0);
        if (m1 < share[p1]) {
            share = {{p1, m1}, {p2, door - m1}};
        } else if (m2 < share[p2]) {
            share = {{p1, door - m2}, {p2, m2}};
        }
    }
    std::vector<double> out(flows.size(), 0.0);
    for (const auto& [p, g] : by.items) {
        double W = 0.0;
        if (take(g, 0.0) > share[p]) {
            double lo = 0.0, hi = 1e9;
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (take(g, mid) > share[p]) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            W = hi;
        }
        for (int i : g) {
            const auto& f = flows[i];
            out[i] = std::min(f.cap.value_or(INF), f.out * f.nbytes / std::max(1.0, W + f.hw + svc[i]));
        }
    }
    return out;
}

std::string in_port(int noc, XY src, XY dst) {
    if (src == dst) {
        return "local";
    }
    if (noc == 0) {
        return src.second != dst.second ? "col" : "row";
    }
    return src.first != dst.first ? "row" : "col";
}

int rect_span(const std::array<int, 4>& r) { return (r[2] - r[0]) + (r[3] - r[1]); }

XY mc_start(int noc, const std::array<int, 4>& r) { return noc == 0 ? XY{r[0], r[1]} : XY{r[2], r[3]}; }

int mc_hops(int noc, XY src, const std::array<int, 4>& r) {
    const XY sc = mc_start(noc, r);
    int h = hops(noc, src, sc) + rect_span(r);
    if (src != sc && r[0] <= src.first && src.first <= r[2] && r[1] <= src.second && src.second <= r[3]) {
        h -= (src.first != sc.first ? 1 : 0) + (src.second != sc.second ? 1 : 0);
    }
    return h;
}

Route mc_tree(int noc, XY src, const std::array<int, 4>& r, const std::vector<XY>& dests) {
    const int x0 = r[0], y0 = r[1], x1 = r[2], y1 = r[3];
    Route links = route(noc, src, mc_start(noc, r));
    links.pop_back();
    if (noc == 0) {
        for (int x = x0; x < x1; ++x) {
            links.push_back(Link::hop(0, {x, y0}, {x + 1, y0}));
        }
        for (int x = x0; x <= x1; ++x) {
            for (int y = y0; y < y1; ++y) {
                links.push_back(Link::hop(0, {x, y}, {x, y + 1}));
            }
        }
    } else {
        for (int x = x1; x > x0; --x) {
            links.push_back(Link::hop(1, {x, y1}, {x - 1, y1}));
        }
        for (int x = x0; x <= x1; ++x) {
            for (int y = y1; y > y0; --y) {
                links.push_back(Link::hop(1, {x, y}, {x, y - 1}));
            }
        }
    }
    for (const auto& d : dests) {
        links.push_back(Link::ej(noc, d));
    }
    return links;
}

namespace {
double door_hol_frac_shared(int k, int cap, int n);
}  // namespace

// The head-of-line fraction (noc.hpp: mechanism, provenance). Exact memo only: the simulation is deterministic.
double door_hol_frac(int k, int cap, int n) {
    if (k <= 1) {
        return 1.0;
    }
    // PSF: a per-thread copy of the shared memo in front of its lock (the default cap and n, k < 64)
    if (cap == DOOR_RD && n == DOOR_HOL_N && k < 64) {
        thread_local std::array<double, 64> fast{};
        double& v = fast[size_t(k)];
        if (v == 0.0) {
            v = door_hol_frac_shared(k, cap, n);
        }
        return v;
    }
    return door_hol_frac_shared(k, cap, n);
}

namespace {
double door_hol_frac_shared(int k, int cap, int n) {
    static std::mutex mu;
    static std::map<std::tuple<int, int, int>, double> memo;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = memo.find({k, cap, n});
        if (it != memo.end()) {
            return it->second;
        }
    }
    // n reads in one column FIFO: each picks a door by the LCG (the readers' bank order, modelled as random); the FIFO
    // head waits while its door holds cap accepted reads; each door serves one read per unit slot. Rate = n / (k x the
    // busiest door's finish).
    uint64_t x = 1;
    std::vector<int64_t> busy(k, 0);
    std::vector<std::deque<int64_t>> fins(k);
    int64_t t = 0;
    for (int i = 0; i < n; ++i) {
        x = (1103515245ULL * x + 12345ULL) & 0x7FFFFFFFULL;
        const int d = int((x >> 16) % uint64_t(k));
        auto& q = fins[d];
        while (!q.empty() && q.front() <= t) {
            q.pop_front();
        }
        while (int(q.size()) >= cap) {
            const int64_t v = q.front();
            q.pop_front();
            t = v > t ? v : t;
        }
        const int64_t st = t > busy[d] ? t : busy[d];
        busy[d] = st + 1;
        q.push_back(st + 1);
    }
    const double r = double(n) / (double(k) * double(*std::max_element(busy.begin(), busy.end())));
    std::lock_guard<std::mutex> lk(mu);
    memo[{k, cap, n}] = r;
    return r;
}
}  // namespace

// max of three resources: channel bytes behind the column FIFO, the per-request floor, the response flits on the link.
double door_read_cycles(double nbytes, double f_ghz, int k) {
    return std::max({nbytes / (ch_bclk(f_ghz) * door_hol_frac(k)), T_REQ_MIN, double(flits(nbytes)) * FLIT / LINK_B});
}

int64_t flits(double nbytes) {
    const int64_t npk = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(nbytes / PKT_MAX)));
    return npk + static_cast<int64_t>(std::ceil(nbytes / FLIT));
}

double lat_oneway(double h) { return L_INJ + L_HOP * h + L_EJ; }

// Issue, request and response NIU in / out, hops both ways, target service, then the flits: in series.
double lat_read(int noc, XY reader, XY target, double nbytes, bool dram, double c_iss_) {
    const int h = hops(noc, reader, target) + hops(noc, target, reader);
    const int svc = T_SVC_L1 + (dram ? T_SVC_DRAM_X : 0);
    return c_iss_ + 2 * (L_INJ + L_EJ) + L_HOP * h + svc + flits(nbytes);
}

double mc_packet(double nbytes, double H, double D, bool reserve, bool posted) {
    double c = flits(nbytes) + PKT_GAP;
    if (reserve) {
        c += PR_FIX + PR_HOP * H;
    } else if (!posted) {
        c += ACK * D;
    }
    return c;
}

double mc_linked_run(double nbytes, double H, double D, bool posted) {
    const int64_t npk = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(nbytes / PKT_MAX)));
    const double first = std::min<double>(nbytes, PKT_MAX);
    double c = mc_packet(first, H, D, true, posted) + (posted ? 0 : ACK * D);
    const double rest = nbytes - first;
    for (int64_t i = 0; i < npk - 1; ++i) {
        const double b = std::min<double>(PKT_MAX, rest - i * PKT_MAX);
        c += mc_packet(b, 0, D, false, posted);
    }
    return c;
}

double mc_unlinked(double nbytes, double H, double D) {
    const int64_t npk = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(nbytes / PKT_MAX)));
    double s = 0;
    for (int64_t i = 0; i < npk; ++i) {
        s += mc_packet(std::min<double>(PKT_MAX, nbytes - i * PKT_MAX), H, D, true);
    }
    return s;
}

double credit_chain(double nrecv, double h_valid, double react) {
    return lat_oneway(h_valid) + react + C_ATOM_ISS + lat_oneway(h_valid) + ATOM_TGT * nrecv;
}

// ------------------------------------------------------------------------------------------------ link sharing
std::vector<double> maxmin(const Flows& flows, const Caps& cap) {
    std::vector<double> rate(flows.size(), 0.0);
    if (flows.empty()) {
        return rate;
    }
    OMap<Link, std::vector<int>> users;
    for (size_t f = 0; f < flows.size(); ++f) {
        for (const auto& l : flows[f].first) {
            users[l].push_back(f);
        }
    }
    const size_t nl = users.size();
    std::vector<double> rem(nl);
    std::vector<int> live(nl);
    for (size_t k = 0; k < nl; ++k) {
        rem[k] = cap.at(users.items[k].first);
        live[k] = users.items[k].second.size();
    }
    std::vector<bool> active(flows.size(), true);
    size_t nactive = flows.size();
    double lvl = 0.0;
    while (nactive) {
        double d_link = 1e18;
        bool any = false;
        for (size_t k = 0; k < nl; ++k) {
            if (live[k] > 0) {
                const double v = rem[k] / live[k];
                d_link = any ? std::min(d_link, v) : v;
                any = true;
            }
        }
        double d_cap = INF;
        for (size_t f = 0; f < flows.size(); ++f) {
            if (active[f]) {
                d_cap = std::min(d_cap, flows[f].second - lvl);
            }
        }
        const double d = std::min(d_link, d_cap);
        lvl += d;
        for (size_t k = 0; k < nl; ++k) {
            if (live[k] > 0) {
                rem[k] -= d * live[k];
            }
        }
        std::set<int> frozen;
        if (d_cap <= d_link + 1e-12) {
            for (size_t f = 0; f < flows.size(); ++f) {
                if (active[f] && flows[f].second - lvl <= 1e-9) {
                    frozen.insert(f);
                }
            }
        }
        if (d_link <= d_cap + 1e-12) {
            for (size_t k = 0; k < nl; ++k) {
                if (live[k] > 0 && rem[k] <= 1e-9) {
                    for (int f : users.items[k].second) {
                        if (active[f]) {
                            frozen.insert(f);
                        }
                    }
                }
            }
        }
        for (int f : frozen) {
            rate[f] = lvl;
            active[f] = false;
            --nactive;
            for (const auto& l : flows[f].first) {
                --live[users.index.at(l)];
            }
        }
    }
    return rate;
}

std::vector<double> fill(double cap, const std::vector<double>& demands) {
    std::vector<size_t> ks(demands.size());
    std::iota(ks.begin(), ks.end(), 0);
    std::stable_sort(ks.begin(), ks.end(), [&](size_t a, size_t b) { return demands[a] < demands[b]; });
    std::vector<double> out(demands.size(), 0.0);
    double left = cap;
    const size_t n = ks.size();
    for (size_t i = 0; i < n; ++i) {
        const size_t k = ks[i];
        const double share = left / static_cast<double>(n - i);
        out[k] = std::min(demands[k], share);
        left -= out[k];
    }
    return out;
}

namespace {

// link -> input port (previous link; nullopt = the flow's source) -> flows, in first-seen order
using Ports = std::vector<std::pair<std::optional<Link>, std::vector<int>>>;
struct LinkPorts {
    Ports ports;
    double cap;
};

std::vector<LinkPorts> build_ports(const std::vector<int>& order, const std::vector<Route>& paths, const Caps& cap) {
    OMap<Link, Ports> at;
    for (int f : order) {
        std::optional<Link> prev;
        for (const auto& l : paths[f]) {
            auto& ports = at[l];
            auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& p) { return p.first == prev; });
            if (it == ports.end()) {
                ports.push_back({prev, {f}});
            } else {
                it->second.push_back(f);
            }
            prev = l;
        }
    }
    std::vector<LinkPorts> lk;
    for (auto& [l, ports] : at.items) {
        lk.push_back({std::move(ports), cap.at(l)});
    }
    return lk;
}

}  // namespace

// PSF step 3 (DESIGN.md 2.36): the same iteration without its per-flow allocations and sorts. A flow's own port
// share does not depend on which of the port's flows asks (the asking flow's demand replaces its rate, and when that
// demand is above every other port's total the port sorts last: its share is what the others leave), so it is computed
// once per (link, port); within the port the others are taken in one sorted order, skipping the asking flow (last when
// its demand is above every other rate). Where a demand is not above the others the general fill() runs: the same
// operations in the same order, the same rates.
std::vector<double> portfair(const Flows& flows, const Caps& cap, int iters) {
    if (flows.empty()) {
        return {};
    }
    const size_t n = flows.size();
    std::vector<Route> paths;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (const auto& f : flows) {
        paths.push_back(f.first);
    }
    const auto lk = build_ports(order, paths, cap);
    std::vector<double> dem(n), r(n);
    for (size_t f = 0; f < n; ++f) {
        dem[f] = flows[f].second;
        r[f] = std::min(dem[f], LINK_B);
    }
    std::vector<double> offer(n), tot, t2, inner;
    std::vector<size_t> ps_order, fo;
    for (int it = 0; it < iters; ++it) {
        offer = dem;
        for (const auto& [ports, c] : lk) {
            if (ports.size() == 1 && ports[0].second.size() == 1) {
                const int f = ports[0].second[0];
                offer[f] = std::min(offer[f], c);
                continue;
            }
            tot.clear();
            for (const auto& [q, fl] : ports) {
                double s = 0;
                for (int g : fl) {
                    s += r[g];
                }
                tot.push_back(s);
            }
            // the ports in fill()'s order (stable by total)
            ps_order.resize(tot.size());
            std::iota(ps_order.begin(), ps_order.end(), 0);
            std::stable_sort(ps_order.begin(), ps_order.end(), [&](size_t a, size_t b) { return tot[a] < tot[b]; });
            for (size_t p = 0; p < ports.size(); ++p) {
                const auto& fl = ports[p].second;
                double tmax = -std::numeric_limits<double>::infinity();
                for (size_t q = 0; q < tot.size(); ++q) {
                    if (q != p) {
                        tmax = std::max(tmax, tot[q]);
                    }
                }
                // the port share when the port sorts last: fill() over the others in order, the rest to it
                double ps_last = 0.0;
                {
                    double left = c;
                    const size_t m = tot.size();
                    size_t i = 0;
                    for (size_t q : ps_order) {
                        if (q == p) {
                            continue;
                        }
                        const double share = left / static_cast<double>(m - i);
                        left -= std::min(tot[q], share);
                        ++i;
                    }
                    ps_last = std::min(std::numeric_limits<double>::infinity(), left / static_cast<double>(m - i));
                }
                // the port's rates in fill()'s order (stable by rate)
                fo.resize(fl.size());
                std::iota(fo.begin(), fo.end(), 0);
                std::stable_sort(fo.begin(), fo.end(), [&](size_t a, size_t b) { return r[fl[a]] < r[fl[b]]; });
                double rmax1 = -std::numeric_limits<double>::infinity(), rmax2 = rmax1;  // the two largest rates
                for (int g : fl) {
                    const double v = r[g];
                    if (v > rmax1) {
                        rmax2 = rmax1;
                        rmax1 = v;
                    } else if (v > rmax2) {
                        rmax2 = v;
                    }
                }
                for (size_t fi = 0; fi < fl.size(); ++fi) {
                    const int f = fl[fi];
                    const double own = tot[p] - r[f] + dem[f];
                    double port_share;
                    if (own > tmax) {
                        port_share = std::min(own, ps_last);
                    } else {
                        t2 = tot;
                        t2[p] = own;
                        port_share = fill(c, t2)[p];
                    }
                    const double rmax_other = r[f] == rmax1 ? rmax2 : rmax1;
                    double within;
                    if (dem[f] > rmax_other) {
                        double left = port_share;
                        const size_t m = fl.size();
                        size_t i = 0;
                        for (size_t k : fo) {
                            if (k == fi) {
                                continue;
                            }
                            const double share = left / static_cast<double>(m - i);
                            left -= std::min(r[fl[k]], share);
                            ++i;
                        }
                        within = std::min(dem[f], left / static_cast<double>(m - i));
                    } else {
                        inner.clear();
                        for (int g : fl) {
                            inner.push_back(g == f ? dem[f] : r[g]);
                        }
                        within = fill(port_share, inner)[fi];
                    }
                    offer[f] = std::min(offer[f], within);
                }
            }
        }
        double mx = 0;
        for (size_t f = 0; f < n; ++f) {
            const double nw = 0.5 * r[f] + 0.5 * offer[f];
            mx = std::max(mx, std::abs(nw - r[f]));
            r[f] = nw;
        }
        if (mx < 1e-3) {
            break;
        }
    }
    return r;
}

std::vector<double> maxmin_fill(const Flows& flows, const Caps& cap) {
    const size_t n = flows.size();
    // links in first-seen order, each with its flows and capacity
    std::vector<std::vector<int>> users;
    std::vector<double> c;
    {
        std::map<Link, size_t> at;
        for (size_t f = 0; f < n; ++f) {
            for (const auto& l : flows[f].first) {
                auto [it, fresh] = at.emplace(l, users.size());
                if (fresh) {
                    users.emplace_back();
                    c.push_back(cap.at(l));
                }
                if (users[it->second].empty() || users[it->second].back() != int(f)) {
                    users[it->second].push_back(int(f));
                }
            }
        }
    }
    const size_t nl = users.size();
    std::vector<double> rate(n, 0.0), F(nl, 0.0);  // F: the link's frozen flows' rates
    std::vector<int> k(nl);                         // the link's unfrozen flows
    for (size_t l = 0; l < nl; ++l) {
        k[l] = int(users[l].size());
    }
    std::vector<char> act(n, 1);
    std::vector<std::vector<size_t>> on(n);  // flow -> its links
    for (size_t l = 0; l < nl; ++l) {
        for (int f : users[l]) {
            on[size_t(f)].push_back(l);
        }
    }
    size_t na = n;
    std::vector<int> fr;
    while (na > 0) {
        double t = std::numeric_limits<double>::infinity();
        for (size_t f = 0; f < n; ++f) {
            if (act[f]) {
                t = std::min(t, flows[f].second);
            }
        }
        for (size_t l = 0; l < nl; ++l) {
            if (k[l]) {
                t = std::min(t, (c[l] - F[l]) / double(k[l]));
            }
        }
        if (std::isinf(t)) {
            break;
        }
        const double tol = 1e-12 * std::max(1.0, std::abs(t));
        fr.clear();
        for (size_t f = 0; f < n; ++f) {
            if (act[f] && flows[f].second <= t + tol) {
                fr.push_back(int(f));
            }
        }
        for (size_t l = 0; l < nl; ++l) {
            if (k[l] && (c[l] - F[l]) / double(k[l]) <= t + tol) {
                for (int f : users[l]) {
                    if (act[size_t(f)]) {
                        fr.push_back(f);
                    }
                }
            }
        }
        for (int f : fr) {
            if (!act[size_t(f)]) {
                continue;
            }
            act[size_t(f)] = 0;
            --na;
            rate[size_t(f)] = t;
            for (size_t l : on[size_t(f)]) {
                F[l] += t;
                k[l] -= 1;
            }
        }
    }
    return rate;
}

RulePrep rule_prep(const Flows& flows) {
    const size_t n = flows.size();
    // links in first-seen order; per link its input ports (previous link or the flow's source) with their (flow, hop)
    struct Port {
        std::optional<Link> key;
        std::vector<std::pair<int, int>> fh;  // (flow, index of this link on its route)
    };
    std::vector<std::vector<Port>> lk;
    RulePrep P;
    std::map<Link, size_t> at;
    P.off.push_back(0);
    for (size_t f = 0; f < n; ++f) {
        std::optional<Link> prev;
        const auto& rt = flows[f].first;
        P.off.push_back(P.off.back() + uint32_t(rt.size()));
        P.dem.push_back(flows[f].second);
        for (size_t h = 0; h < rt.size(); ++h) {
            const auto& l = rt[h];
            auto [it, fresh] = at.emplace(l, lk.size());
            if (fresh) {
                lk.emplace_back();
                P.links.push_back(l);
            }
            auto& L = lk[it->second];
            size_t p = 0;
            while (p < L.size() && L[p].key != prev) {
                ++p;
            }
            if (p == L.size()) {
                L.push_back(Port{prev, {}});
            }
            L[p].fh.emplace_back(int(f), int(h));
            prev = l;
        }
    }
    P.lport.push_back(0);
    P.pfh.push_back(0);
    for (const auto& L : lk) {
        for (const auto& port : L) {
            for (const auto& [f, h] : port.fh) {
                P.fh_f.push_back(f);
                P.fh_h.push_back(h);
            }
            P.pfh.push_back(uint32_t(P.fh_f.size()));
        }
        P.lport.push_back(uint32_t(P.pfh.size() - 1));
    }
    return P;
}

std::vector<double> rule_run(const RulePrep& P, const Caps& cap) {
    const size_t n = P.dem.size(), nl = P.links.size();
    std::vector<double> c(nl);
    for (size_t l = 0; l < nl; ++l) {
        c[l] = cap.at(P.links[l]);
    }
    std::vector<double> out(P.off.back());  // per flow, its rate out of each link of its route
    for (size_t f = 0; f < n; ++f) {
        for (uint32_t i = P.off[f]; i < P.off[f + 1]; ++i) {
            out[i] = P.dem[f];
        }
    }
    auto in_of = [&](size_t e) {
        const int f = P.fh_f[e], h = P.fh_h[e];
        return h == 0 ? P.dem[size_t(f)] : out[P.off[size_t(f)] + uint32_t(h - 1)];
    };
    std::vector<double> offer, grant;
    std::vector<size_t> ord;
    for (int pass = 0; pass < 200; ++pass) {
        bool changed = false;
        for (size_t li = 0; li < nl; ++li) {
            const uint32_t p0 = P.lport[li], np = P.lport[li + 1] - p0;
            offer.assign(np, 0.0);
            for (uint32_t p = 0; p < np; ++p) {
                for (uint32_t e = P.pfh[p0 + p]; e < P.pfh[p0 + p + 1]; ++e) {
                    offer[p] += in_of(e);
                }
            }
            // water-fill the capacity over the ports' offers
            ord.resize(np);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return offer[a] < offer[b]; });
            grant.assign(np, 0.0);
            double left = c[li];
            for (size_t i = 0; i < np; ++i) {
                const size_t p = ord[i];
                const double share = left / double(np - i);
                grant[p] = std::min(offer[p], share);
                left -= grant[p];
            }
            for (uint32_t p = 0; p < np; ++p) {
                const double k = offer[p] > 0.0 && grant[p] < offer[p] ? grant[p] / offer[p] : 1.0;
                for (uint32_t e = P.pfh[p0 + p]; e < P.pfh[p0 + p + 1]; ++e) {
                    const double v = in_of(e) * k;
                    double& o = out[P.off[size_t(P.fh_f[e])] + uint32_t(P.fh_h[e])];
                    if (std::abs(v - o) > 1e-12 * std::max(1.0, std::abs(o))) {
                        changed = true;
                    }
                    o = v;
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    std::vector<double> r(n, 0.0);
    for (size_t f = 0; f < n; ++f) {
        r[f] = P.off[f + 1] == P.off[f] ? P.dem[f] : out[P.off[f + 1] - 1];
    }
    return r;
}

std::vector<double> rule_r(const Flows& flows, const Caps& cap) { return rule_run(rule_prep(flows), cap); }

double level(double cap, const std::vector<double>& others) {
    double left = cap;
    const size_t n = others.size() + 1;
    for (size_t i = 0; i < others.size(); ++i) {
        const double share = left / static_cast<double>(n - i);
        if (others[i] >= share) {
            return share;
        }
        left -= others[i];
    }
    return left;
}

namespace {

// level(cap, o2) for o2 = sv without one copy of the value v (sv sorted, k = sv.size()): the same operations as
// level on that array. pre / at: the water-filling over sv with o2's denominators until its first return (i_ret;
// sv.size() when none), computed once per port and shared by its flows (P8)
struct WithinPre {
    std::vector<double> left;  // left before step i, i <= i_ret
    size_t i_ret = 0;  // the step it returned at (k: none)
    double ret = 0;
};
void within_pre(double cap, const double* sv, size_t k, WithinPre& w) {
    w.left.clear();
    double left = cap;
    for (size_t i = 0; i < k; ++i) {
        w.left.push_back(left);
        if (i + 1 >= k) {  // o2 has k - 1 entries: step i exists for i < k - 1 only
            break;
        }
        const double share = left / static_cast<double>(k - i);
        if (sv[i] >= share) {
            w.i_ret = i;
            w.ret = share;
            return;
        }
        left -= sv[i];
    }
    w.i_ret = k;
}
double within_at(const WithinPre& w, const double* sv, size_t k, double v) {
    size_t j = 0;
    while (sv[j] != v) {
        ++j;
    }
    if (j > w.i_ret) {  // the prefix returned at a step before the skipped value
        return w.ret;
    }
    // steps i < j are the prefix's (they did not return); from j on o2[i] = sv[i + 1]
    double left = w.left[j];
    for (size_t i = j; i + 1 < k; ++i) {
        const double share = left / static_cast<double>(k - i);
        if (sv[i + 1] >= share) {
            return share;
        }
        left -= sv[i + 1];
    }
    return left;
}

}  // namespace

// P8 (DESIGN.md 2.39): the same event loop and the same iteration as before, on dense arrays. The links' ports are
// built once over every flow with bytes and filtered at each landing to the flows still sending: a port's flows keep
// their order (the totals sum in it), ports and links left empty drop out, and the order of links and ports moves no
// value (offers are minima, port totals are sorted before the water-filling). Within a port, a flow's share is the
// water-filling of the other flows' rates in sorted order: one sorted copy per port, the asking flow's value skipped.
std::pair<double, std::vector<double>> portfair_finish(
    const std::vector<Route>& paths, const std::vector<double>& sizes, const Caps& cap, int iters, double tol) {
    const size_t n = sizes.size();
    std::vector<int> rem_order;
    std::vector<double> rem(n, 0.0), r(n, LINK_B), land(n, -1.0);
    for (size_t f = 0; f < n; ++f) {
        if (sizes[f] > 0) {
            rem_order.push_back(f);
            rem[f] = sizes[f];
        }
    }
    if (rem_order.empty()) {
        return {0.0, land};
    }
    const auto all = build_ports(rem_order, paths, cap);
    std::vector<char> alive(n, 0);
    for (int f : rem_order) {
        alive[f] = 1;
    }
    // the alive structure: per link its cap and ports [cp[l], cp[l + 1]), per port its flows [pf[q], pf[q + 1])
    std::vector<double> cc;
    std::vector<uint32_t> cp, pf;
    std::vector<int> fl;
    std::vector<double> offer(n, 1e18), nw(n), tot, others, sv;
    WithinPre wp;
    double t = 0.0;
    while (!rem_order.empty()) {
        cc.clear();
        cp.assign(1, 0);
        pf.assign(1, 0);
        fl.clear();
        for (const auto& [ports, c] : all) {
            size_t np = 0;
            for (const auto& [q, flows] : ports) {
                size_t nq = 0;
                for (int g : flows) {
                    if (alive[g]) {
                        fl.push_back(g);
                        ++nq;
                    }
                }
                if (nq) {
                    pf.push_back(uint32_t(fl.size()));
                    ++np;
                }
            }
            if (np) {
                cc.push_back(c);
                cp.push_back(uint32_t(pf.size() - 1));
            }
        }
        for (int it = 0; it < iters; ++it) {
            for (int f : rem_order) {
                offer[f] = 1e18;
            }
            for (size_t li = 0; li < cc.size(); ++li) {
                const double c = cc[li];
                const uint32_t p0 = cp[li], p1 = cp[li + 1];
                if (p1 - p0 == 1 && pf[p0 + 1] - pf[p0] == 1) {
                    const int f = fl[pf[p0]];
                    if (c < offer[f]) {
                        offer[f] = c;
                    }
                    continue;
                }
                const size_t np = p1 - p0;
                tot.resize(np);
                for (size_t i = 0; i < np; ++i) {
                    double sm = 0;
                    for (uint32_t q = pf[p0 + i]; q < pf[p0 + i + 1]; ++q) {
                        sm += r[fl[q]];
                    }
                    tot[i] = sm;
                }
                for (size_t i = 0; i < np; ++i) {
                    others.clear();
                    for (size_t j = 0; j < np; ++j) {
                        if (j != i) {
                            others.push_back(tot[j]);
                        }
                    }
                    std::sort(others.begin(), others.end());
                    const double ps = level(c, others);
                    const uint32_t q0 = pf[p0 + i], q1 = pf[p0 + i + 1];
                    if (q1 - q0 == 1) {
                        if (ps < offer[fl[q0]]) {
                            offer[fl[q0]] = ps;
                        }
                        continue;
                    }
                    sv.clear();
                    for (uint32_t q = q0; q < q1; ++q) {
                        sv.push_back(r[fl[q]]);
                    }
                    std::sort(sv.begin(), sv.end());
                    within_pre(ps, sv.data(), sv.size(), wp);
                    for (uint32_t q = q0; q < q1; ++q) {
                        const int f = fl[q];
                        const double within = within_at(wp, sv.data(), sv.size(), r[f]);
                        if (within < offer[f]) {
                            offer[f] = within;
                        }
                    }
                }
            }
            double mx = 0;
            for (int f : rem_order) {
                nw[f] = 0.5 * r[f] + 0.5 * offer[f];
                mx = std::max(mx, std::abs(nw[f] - r[f]));
            }
            for (int f : rem_order) {
                r[f] = nw[f];
            }
            if (mx < tol) {
                break;
            }
        }
        double dt = INF;
        for (int f : rem_order) {
            dt = std::min(dt, rem[f] / std::max(r[f], 1e-9));
        }
        t += dt;
        std::vector<int> keep;
        for (int f : rem_order) {
            rem[f] -= r[f] * dt;
            if (rem[f] <= 1e-6 * sizes[f]) {
                land[f] = t;
                alive[f] = 0;
            } else {
                keep.push_back(f);
            }
        }
        rem_order = keep;
    }
    return {t, land};
}

XY eth_core(int ch) { return {ETH_X[ch], ETH_Y}; }

// Each stream's cap is its RISC loop's rate in wire B/clk (pkt_bytes per loop_us, ETH_PKT_FLITS x FLIT on the wire);
// max-min over the shared links; time per packet = wire bytes / rate, in us at f GHz. DESIGN §2.17.X3.
std::vector<double> eth_stream_times(const std::vector<EthStream>& streams, double f_ghz, double pkt_bytes, int pkt_flits) {
    Flows flows;
    for (const auto& s : streams) {
        const double cap =
            s.loop_us != 0 ? pkt_bytes / (s.loop_us * 1e3 * f_ghz) * pkt_flits * FLIT / pkt_bytes : 1e9;
        flows.push_back({route(s.noc, s.worker, eth_core(s.ch)), cap});
    }
    const auto rates = maxmin(flows);
    std::vector<double> out;
    for (size_t i = 0; i < streams.size(); ++i) {
        out.push_back(pkt_flits * FLIT / std::max(rates[i], 1e-9) / (f_ghz * 1e3));
    }
    return out;
}

// Debug hook WRDOOR (_debug.py): "1" prices the DRAM write door by the probe form WR_DOOR_PKT + WR_DOOR_FLIT x flits
// (PWR, A / B only); default (unset) N14's 45.8 cycles per 2 KB page. DESIGN §2.33 round 16 and the DBK2 note.
// PIN-1 (noc.hpp at_clock_us): debug hook PIN1=1 scales the µs latencies and floors with the clock
bool pin1_enabled() { return debug::get_or("PIN1", "") == "1"; }

bool wr_door_legacy() { return debug::get_or("WRDOOR", "") != "1"; }  // PWR held: N14 unless WRDOOR=1
// AICLK cycles a DRAM door takes to ingest one write packet (one page). Mechanism: a door ingests slower than a link
// passes a page (33 flit cycles), so the writes' paths back up behind it (DESIGN §2.18 CLK G33, N14).
// Default, 45.8 x page / 2048: Measured: W1, exabox 236954 on qb2-120-p01t01, one door 45.7-45.8 cycles per 2 KB page
// (N14: the pace is in AICLK cycles, not GDDR time); scaled linearly by page bytes (DESIGN §2.33 round 16: only 2 KB
// points were measured; byte scaling under-prices small pages, -9 % at 1088 B, -24 % at 576 B, against the probe).
// Round 16 found 47.2-47.7 on two healthy hosts and reads N14's point as p01t01's (now an excluded host); kept as the
// default until the deep-block term is device-checked against the probe form (DBK2). Probe form: noc.hpp (FITTED).
double wr_door_cyc(double page_bytes) {
    return wr_door_legacy() ? 45.8 * page_bytes / 2048.0 : WR_DOOR_PKT + WR_DOOR_FLIT * wr_flits(page_bytes);
}

}  // namespace ttnn::experimental::prim::automatmul::noc
