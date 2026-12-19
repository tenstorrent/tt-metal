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

// The head-of-line fraction (noc.hpp: mechanism, derivation): the slotted chain's exact stationary values for
// DOOR_RD = 8 accepted reads per door
double door_hol_frac(int k) {
    static_assert(DOOR_RD == 8, "door_hol_frac's values are the chain's for 8 accepted reads per door");
    switch (k) {
        case 0:
        case 1: return 1.0;
        case 2: return 17.0 / 18.0;
        case 3: return 1029108784107784169.0 / 1125253248977475313.0;
        case 4: return 0.894347065741728;
        default: throw std::invalid_argument("noc::door_hol_frac: a door column has at most 4 doors");
    }
}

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

// coupled_pace (DOOR1, DESIGN.md 2.84; replaces FIT5's tree_grant + SPM9 run4). Closed fluid model of the DRAM doors'
// request service with finite windows: reader i keeps win_i requests in flight, its pace x_i = min(own_i, win_i / (rt_i
// + wait_i)). Two exact, finite stages:
// (1) door prices: every door is a FIFO server; a door's price p_d is the wait that clears it, sum_i frac_i,d
//     min(own_i, win_i / (rt_i + p_d)) = door_cap_d - the load of readers already fixed. The door with the highest
//     price binds every one of its readers (a reader's latency is rt_i + its highest door price, and no other door's
//     price is above it), so the doors are fixed in descending price, each by one monotone root find: <= 8 rounds.
// (2) door trees: at each reader's binding door the queue beyond the door's DOOR_RD - 1 waiting reads spills into its
//     request tree: the router's output serves its input ports by round robin, a port its VC buffers by round robin,
//     a buffer holds REQ_VC_BUF requests (fills back up the tree, then the router above arbitrates), and the readers
//     queued in one buffer share its wait. Solved top-down once per door (door_tree): the readers bound at the door
//     closed (window-driven, capped at the pace their other doors leave room for), the rest open at their stage-1
//     pace. Every-bank readers have no room at their other doors (all are saturated together): they stay at the near
//     fair stage-1 paces (spread from rt only); one-door readers get the tree's hierarchical shares, flattened by their
//     windows (a port whose readers' windows cannot keep it busy takes less than its round-robin share).
// win = +inf (default, FIT5's backlogged API): a reader's demand is own regardless of its wait; at a door those
// readers alone overload, the price is infinite and they share its room by water-filling their paces.
namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
struct TKey {
    int lvl;  // 0: router input port (the arriving link, or the injection), 1: its VC buffer
    bool inj;
    Link link;
    int dl;
    auto operator<=>(const TKey&) const = default;
};
struct TreeIn {
    std::vector<std::vector<TKey>> path;  // per member: from the door upwards, P / V levels alternating
    std::vector<double> frac, win, rt, cap;
};
inline double tdem(const TreeIn& t, size_t i, double s) {
    if (std::isinf(t.win[i])) {
        return t.frac[i] * t.cap[i];
    }
    return t.frac[i] * std::min(t.cap[i], t.win[i] / (t.rt[i] + s));
}
// smallest wait w >= 0 (added to base) with sum dem(base + w) <= target; +inf when the members' window-free demand
// alone exceeds it. Bracketed bisection on a nonincreasing function: deterministic, to the double's resolution.
double fill_wait(const TreeIn& t, const std::vector<size_t>& m, double target, double base) {
    auto D = [&](double w) {
        double s = 0.0;
        for (size_t i : m) {
            s += tdem(t, i, base + w);
        }
        return s;
    };
    if (D(0.0) <= target) {
        return 0.0;
    }
    double lim = 0.0;
    for (size_t i : m) {
        lim += std::isinf(t.win[i]) ? t.frac[i] * t.cap[i] : 0.0;
    }
    if (lim >= target) {
        return kInf;
    }
    double lo = 0.0, hi = 1.0;
    while (D(hi) > target) {
        lo = hi;
        hi *= 2.0;
    }
    for (int k = 0; k < 200 && hi - lo > 1e-13 * hi; ++k) {
        const double mid = 0.5 * (lo + hi);
        (D(mid) > target ? lo : hi) = mid;
    }
    return hi;
}
// round-robin water-fill of c over groups offering off (in the groups' order) -> grants
std::vector<double> rr_fill(const std::vector<double>& off, double c) {
    std::vector<size_t> ord(off.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return off[a] < off[b]; });
    std::vector<double> g(off.size(), 0.0);
    double left = c;
    for (size_t j = 0; j < ord.size(); ++j) {
        g[ord[j]] = std::min(off[ord[j]], left / double(ord.size() - j));
        left -= g[ord[j]];
    }
    return g;
}
std::vector<std::pair<TKey, std::vector<size_t>>> group_by(const TreeIn& t, const std::vector<size_t>& m, size_t depth) {
    std::vector<std::pair<TKey, std::vector<size_t>>> gs;  // first-seen order (deterministic)
    for (size_t i : m) {
        const TKey& k = t.path[i][depth];
        auto it = std::find_if(gs.begin(), gs.end(), [&](const auto& g) { return g.first == k; });
        if (it == gs.end()) {
            gs.push_back({k, {i}});
        } else {
            it->second.push_back(i);
        }
    }
    return gs;
}
// one router output's grant c over its ports (P level at depth) and their VC buffers (V level at depth + 1); base =
// the wait every member already has downstream. Fills wait[] and, for backlogged injections, leaf[] (the member's grant).
void tree_node(const TreeIn& t, const std::vector<size_t>& m, size_t depth, double c, double base,
               std::vector<double>& wait, std::vector<double>& leaf) {
    const auto ports = group_by(t, m, depth);
    std::vector<double> offp;
    for (const auto& [k, g] : ports) {
        double o = 0.0;
        for (size_t i : g) {
            o += tdem(t, i, base);
        }
        offp.push_back(o);
    }
    const auto gp = rr_fill(offp, c);
    for (size_t p = 0; p < ports.size(); ++p) {
        const auto& g = ports[p].second;
        if (offp[p] <= gp[p]) {
            for (size_t i : g) {
                wait[i] = base;
            }
            continue;
        }
        const auto vcs = group_by(t, g, depth + 1);
        std::vector<double> offv;
        for (const auto& [k, v] : vcs) {
            double o = 0.0;
            for (size_t i : v) {
                o += tdem(t, i, base);
            }
            offv.push_back(o);
        }
        const auto gv = rr_fill(offv, gp[p]);
        for (size_t q = 0; q < vcs.size(); ++q) {
            const auto& v = vcs[q].second;
            if (offv[q] <= gv[q]) {
                for (size_t i : v) {
                    wait[i] = base;
                }
                continue;
            }
            const double w = fill_wait(t, v, gv[q], base);
            if (vcs[q].first.inj) {  // the readers' own issue queue: unbounded, the grant is theirs (by demand)
                const double at = base + (std::isinf(w) ? 0.0 : w);
                double tot = 0.0;
                size_t nunb = 0;
                for (size_t i : v) {
                    const double di = tdem(t, i, at);
                    tot += di;
                    nunb += std::isinf(di) ? 1 : 0;
                }
                for (size_t i : v) {  // by demand; readers asking without limit split it equally
                    const double di = tdem(t, i, at);
                    wait[i] = base + w;
                    leaf[i] = nunb > 0 ? (std::isinf(di) ? gv[q] / double(nunb) : 0.0) : (tot > 0.0 ? gv[q] * di / tot : 0.0);
                }
            } else if (!std::isinf(w) && gv[q] * w <= double(REQ_VC_BUF)) {
                for (size_t i : v) {
                    wait[i] = base + w;
                }
            } else {  // the buffer is full: its router's output arbitrates one hop up
                tree_node(t, v, depth + 2, gv[q], base + double(REQ_VC_BUF) / gv[q], wait, leaf);
            }
        }
    }
}
// one door: the pace it allows each member (win / (rt + wait), or a backlogged issue queue's grant / frac)
std::vector<double> door_tree(const TreeIn& t, double door_cap) {
    const size_t n = t.path.size();
    std::vector<double> wait(n, 0.0), leaf(n, -1.0);
    std::vector<size_t> all(n);
    std::iota(all.begin(), all.end(), 0);
    const double s0 = fill_wait(t, all, door_cap, 0.0);
    if (s0 > 0.0) {
        const double fifo = double(DOOR_RD - 1) / door_cap;  // the door's accepted reads waiting for the channel
        if (s0 <= fifo) {
            std::fill(wait.begin(), wait.end(), s0);
        } else {
            tree_node(t, all, 0, door_cap, fifo, wait, leaf);
        }
    }
    std::vector<double> r(n);
    for (size_t i = 0; i < n; ++i) {
        r[i] = leaf[i] >= 0.0 ? leaf[i] / t.frac[i] : (std::isinf(t.win[i]) ? kInf : t.win[i] / (t.rt[i] + wait[i]));
    }
    return r;
}
std::vector<TKey> tree_path(int noc, XY src, XY door) {
    const auto rt = route(noc, src, door);
    const auto dl = req_dateline(noc, rt);
    std::vector<TKey> p;
    for (int k = static_cast<int>(rt.size()) - 2; k >= 0; --k) {  // the door router's input first, up to the source
        if (rt[k].kind == Link::Inject) {
            const Link l = Link::inj(0, rt[k].a);
            p.push_back(TKey{0, true, l, 0});
            p.push_back(TKey{1, true, l, 0});
        } else {
            p.push_back(TKey{0, false, rt[k], 0});
            p.push_back(TKey{1, false, rt[k], dl[k]});
        }
    }
    return p;
}
}  // namespace

namespace {
// DOOR3 (DESIGN.md 2.84 "DOOR3"): coupled_pace's response-link resources. Columns 0..7 of fx / cx are the doors
// (frac, door_cap); then one column per link of the responses' routes (route(noc, door, reader): inject at the door's
// NIU, hops, eject at the reader) that can bind: its load with every reader at min(own, win / rt) exceeds its capacity
// LINK_B / (flits(page) x FLIT) pages a cycle. Reader i's coefficient on link l = the sum of frac[i][d] over the doors d
// whose responses to it cross l. Links in first-seen order (readers in order, doors 0..7, along the route).
void resp_links(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const std::vector<double>& win,
    const std::vector<double>& rt,
    const std::vector<double>& door_cap,
    double resp_bytes,
    std::vector<std::vector<double>>& fx,
    std::vector<double>& cx,
    std::vector<std::vector<char>>& ldoor) {
    const auto& ep = noc == 0 ? EP_NOC0 : EP_NOC1;
    const size_t n = readers.size(), nd = ep.size();
    const double lc = LINK_B / (double(flits(resp_bytes)) * double(FLIT));
    std::map<Link, size_t> id;
    std::vector<std::vector<std::pair<size_t, double>>> col;  // per link: (reader, coefficient)
    std::vector<std::vector<char>> cdoor;                      // per link: the doors whose responses cross it
    for (size_t i = 0; i < n; ++i) {
        for (size_t d = 0; d < nd; ++d) {
            if (frac[i][d] <= 0.0 || ep[d] == readers[i]) {
                continue;
            }
            for (const Link& l : route(noc, ep[d], readers[i])) {
                auto it = id.find(l);
                if (it == id.end()) {
                    it = id.emplace(l, col.size()).first;
                    col.emplace_back();
                    cdoor.emplace_back(nd, 0);
                }
                cdoor[it->second][d] = 1;
                auto& c = col[it->second];
                if (!c.empty() && c.back().first == i) {
                    c.back().second += frac[i][d];
                } else {
                    c.emplace_back(i, frac[i][d]);
                }
            }
        }
    }
    std::vector<size_t> keep;
    for (size_t l = 0; l < col.size(); ++l) {
        double ub = 0.0;
        for (const auto& [i, a] : col[l]) {
            const double w = win.empty() ? kInf : win[i], r = rt.empty() ? 0.0 : rt[i];
            ub += a * std::min(own[i], r > 0.0 ? w / r : kInf);
        }
        if (ub > lc) {
            keep.push_back(l);
        }
    }
    fx.assign(n, std::vector<double>(nd + keep.size(), 0.0));
    cx.assign(door_cap.begin(), door_cap.end());
    for (size_t i = 0; i < n; ++i) {
        std::copy(frac[i].begin(), frac[i].end(), fx[i].begin());
    }
    ldoor.clear();
    for (size_t k = 0; k < keep.size(); ++k) {
        for (const auto& [i, a] : col[keep[k]]) {
            fx[i][nd + k] = a;
        }
        cx.push_back(lc);
        ldoor.push_back(cdoor[keep[k]]);
    }
}

// DOOR4 (DESIGN.md 2.84 "DOOR4"): readers whose in-flight blocks visit the doors in phases. phase[i][d] numbers the
// doors reader i reads at the same time (a block pair's banks); the phases follow each other, so the reader's cycle is
// time-additive: nph windows of pages in sum_g (rt_i + the wait of phase g's slowest door). Stage 1 is unchanged (its
// price p_i = win_i / pace_i - rt_i is the same per phase, the phases being alike). Every door's request tree is then
// solved once with each phased reader closed: at door d it asks frac_i,d nph win_i pages per cycle of (rt_i + s) + its
// other phases at the stage-1 price, (nph - 1)(rt_i + p_i); the readers without phases open at their stage-1 paces. A
// door runs at its capacity, or, when its responses cross a link stage 1 saturates, at the rate stage 1 serves it
// (the link holds the door's read slots). pace_i = min(own_i, nph win_i / sum_g (rt_i + max over g's doors of the wait)).
// One pass (the coupled fixed point of the phase trees is antitone; its damped solve is within 3 % on rowp rpb).
template <class FW, class FR>
void phased_trees(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const FW& W,
    const FR& RT,
    const std::vector<double>& p1,
    const std::vector<int>& nph,
    const std::vector<std::vector<int>>& phase,
    const std::vector<double>& load,
    const std::vector<std::vector<char>>& ldoor,
    const std::vector<double>& CAP,
    std::vector<double>& pace) {
    const auto& ep = noc == 0 ? EP_NOC0 : EP_NOC1;
    const size_t n = readers.size(), nd = ep.size();
    std::vector<std::vector<double>> pw(n);  // per phased reader: its phases' waits
    for (size_t i = 0; i < n; ++i) {
        if (nph[i] > 1) {
            pw[i].assign(size_t(nph[i]), 0.0);
        }
    }
    for (size_t d = 0; d < nd; ++d) {
        double served = 0.0;
        bool any = false, linked = false;
        for (size_t i = 0; i < n; ++i) {
            if (frac[i][d] > 0.0) {
                served += frac[i][d] * p1[i];
                any = any || nph[i] > 1;
            }
        }
        for (size_t k = 0; k < ldoor.size(); ++k) {  // a saturated link this door's responses cross
            linked = linked || (ldoor[k][d] && load[nd + k] >= CAP[nd + k] * (1.0 - 1e-9));
        }
        if (!any) {
            continue;
        }
        TreeIn t;
        std::vector<size_t> idx;
        for (size_t i = 0; i < n; ++i) {
            if (frac[i][d] <= 0.0) {
                continue;
            }
            idx.push_back(i);
            t.path.push_back(tree_path(noc, readers[i], ep[d]));
            if (nph[i] > 1) {
                const double k = double(nph[i]), p = std::max(0.0, W(i) / p1[i] - RT(i));
                t.frac.push_back(frac[i][d]);
                t.win.push_back(k * W(i));
                t.rt.push_back(RT(i) + (k - 1.0) * (RT(i) + p));
                t.cap.push_back(kInf);
            } else {
                t.frac.push_back(frac[i][d]);
                t.win.push_back(W(i));
                t.rt.push_back(RT(i));
                t.cap.push_back(p1[i]);
            }
        }
        const auto r = door_tree(t, linked ? std::min(CAP[d], served) : CAP[d]);
        for (size_t j = 0; j < idx.size(); ++j) {
            const size_t i = idx[j];
            if (nph[i] > 1 && r[j] > 0.0) {
                const double w = std::max(0.0, t.win[j] / r[j] - t.rt[j]);
                auto& g = pw[i][size_t(phase[i][d])];
                g = std::max(g, w);
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (nph[i] > 1) {
            double cyc = 0.0;
            for (double w : pw[i]) {
                cyc += RT(i) + w;
            }
            pace[i] = std::min(own[i], double(nph[i]) * W(i) / cyc);
        }
    }
}

}  // namespace

Coupled coupled_pace(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const std::vector<double>& door_cap,
    const std::vector<double>& win,
    const std::vector<double>& rt,
    double resp_bytes,
    const std::vector<std::vector<int>>& phase) {
    const auto& ep = noc == 0 ? EP_NOC0 : EP_NOC1;
    const size_t n = readers.size(), nd = ep.size();
    // DOOR3: with resp_bytes > 0 the response network's links are resources too (resp_links): reader i loads link l
    // with the sum of frac[i][d] over the doors whose responses to it cross l, a link carries LINK_B / (bytes on the
    // wire per page) pages a cycle. Stage 1 prices doors and links alike; stage 2 (request trees) is per door.
    std::vector<std::vector<double>> fx;
    std::vector<double> cx;
    std::vector<std::vector<char>> ldoor;
    if (resp_bytes > 0.0) {
        resp_links(noc, readers, frac, own, win, rt, door_cap, resp_bytes, fx, cx, ldoor);
    }
    const bool rx = resp_bytes > 0.0;
    const auto& F = rx ? fx : frac;
    const auto& CAP = rx ? cx : door_cap;
    const size_t nr = rx ? cx.size() : nd;
    auto W = [&](size_t i) { return win.empty() ? kInf : win[i]; };
    auto RT = [&](size_t i) { return rt.empty() ? 0.0 : rt[i]; };
    Coupled o{std::vector<double>(n, 0.0), std::vector<double>(nd, 0.0)};
    std::vector<int> bind(n, -1);
    std::vector<char> fixed(n, 0), done(nr, 0);
    std::vector<double> load(nr, 0.0);
    // stage 1: door prices, highest first
    for (size_t round = 0; round < nr; ++round) {
        int best = -1;
        double bp = -1.0;
        for (size_t d = 0; d < nr; ++d) {
            if (done[d]) {
                continue;
            }
            TreeIn t;
            std::vector<size_t> m;
            for (size_t i = 0; i < n; ++i) {
                if (!fixed[i] && F[i][d] > 0.0) {
                    m.push_back(t.frac.size());
                    t.frac.push_back(F[i][d]);
                    t.win.push_back(W(i));
                    t.rt.push_back(RT(i));
                    t.cap.push_back(own[i]);
                }
            }
            if (m.empty()) {
                continue;
            }
            const double room = CAP[d] - load[d];
            const double p = room <= 0.0 ? kInf : fill_wait(t, m, room, 0.0);
            if (p > bp) {
                bp = p;
                best = int(d);
            }
        }
        if (best < 0) {
            break;
        }
        const size_t d = size_t(best);
        done[d] = 1;
        const double room = std::max(0.0, CAP[d] - load[d]);
        std::vector<size_t> m;
        for (size_t i = 0; i < n; ++i) {
            if (!fixed[i] && F[i][d] > 0.0) {
                m.push_back(i);
            }
        }
        if (!std::isinf(bp)) {
            for (size_t i : m) {
                o.pace[i] = std::min(own[i], std::isinf(W(i)) ? kInf : W(i) / (RT(i) + bp));
            }
        } else {  // window-free readers overload the door: water-fill their paces (finite-window readers starve)
            std::vector<size_t> u;
            for (size_t i : m) {
                if (std::isinf(W(i))) {
                    u.push_back(i);
                } else {
                    o.pace[i] = 0.0;
                }
            }
            std::stable_sort(u.begin(), u.end(), [&](size_t a, size_t b) { return own[a] < own[b]; });
            double left = room, wsum = 0.0;
            for (size_t i : u) {
                wsum += F[i][d];
            }
            for (size_t i : u) {
                const double lv = left / wsum;
                o.pace[i] = std::min(own[i], lv);
                left -= o.pace[i] * F[i][d];
                wsum -= F[i][d];
            }
        }
        for (size_t i : m) {
            fixed[i] = 1;
            bind[i] = int(d);
            for (size_t e = 0; e < nr; ++e) {
                load[e] += F[i][e] * o.pace[i];
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!fixed[i]) {
            o.pace[i] = own[i];  // reads no door
        }
    }
    // stage 2: each door's request tree among the readers it binds, each capped at the room its other doors leave
    const std::vector<double> p1 = o.pace;
    // DOOR4: readers whose blocks visit the doors in phases (nph >= 2, finite window) are solved apart (phased_trees)
    std::vector<int> nph(n, 1);
    if (!phase.empty()) {
        for (size_t i = 0; i < n; ++i) {
            int m = -1;
            for (size_t d = 0; d < nd; ++d) {
                if (frac[i][d] > 0.0) {
                    m = std::max(m, phase[i][d]);
                }
            }
            nph[i] = std::isinf(W(i)) || !fixed[i] || o.pace[i] <= 0.0 ? 1 : std::max(1, m + 1);
        }
    }
    for (size_t d = 0; d < nd; ++d) {
        TreeIn t;
        std::vector<size_t> idx;
        bool any = false;
        for (size_t i = 0; i < n; ++i) {
            if (frac[i][d] <= 0.0) {
                continue;
            }
            double cap = p1[i];
            if (bind[i] == int(d) && nph[i] == 1) {
                any = true;
                cap = own[i];
                for (size_t e = 0; e < nr; ++e) {
                    if (e != d && F[i][e] > 0.0) {
                        cap = std::min(cap, p1[i] + std::max(0.0, CAP[e] - load[e]) / F[i][e]);
                    }
                }
            }
            idx.push_back(i);
            t.path.push_back(tree_path(noc, readers[i], ep[d]));
            t.frac.push_back(frac[i][d]);
            t.win.push_back(W(i));
            t.rt.push_back(RT(i));
            t.cap.push_back(cap);
        }
        if (!any) {
            continue;
        }
        const auto r = door_tree(t, CAP[d]);
        for (size_t j = 0; j < idx.size(); ++j) {
            if (bind[idx[j]] == int(d) && nph[idx[j]] == 1) {
                o.pace[idx[j]] = std::min(t.cap[j], r[j]);
            }
        }
    }
    if (*std::max_element(nph.begin(), nph.end()) > 1) {
        phased_trees(noc, readers, frac, own, W, RT, p1, nph, phase, load, ldoor, CAP, o.pace);
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t d = 0; d < nd; ++d) {
            o.served[d] += frac[i][d] > 0.0 ? o.pace[i] * frac[i][d] : 0.0;
        }
    }
    return o;
}

// coupled_drain (DOOR1, DESIGN.md 2.84): finite work. Reader i has work[i] pages left; phases end at reader completions
// (<= N phases); in each phase the active readers run at coupled_pace among themselves. Exact for the fluid model.
// A burst (every reader's block issued at once into an empty tree: block 0) is the same drain with win = +inf and
// work = the block's pages. -> per reader its finish time (cycles from 0).
std::vector<double> coupled_drain(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const std::vector<double>& door_cap,
    const std::vector<double>& work,
    const std::vector<double>& win,
    const std::vector<double>& rt,
    double resp_bytes,
    const std::vector<std::vector<int>>& phase) {
    const size_t n = readers.size();
    std::vector<double> left = work, fin(n, 0.0);
    std::vector<size_t> act;
    for (size_t i = 0; i < n; ++i) {
        if (left[i] > 0.0) {
            act.push_back(i);
        }
    }
    double t = 0.0;
    while (!act.empty()) {
        std::vector<XY> r;
        std::vector<std::vector<double>> f;
        std::vector<double> o, w, q;
        std::vector<std::vector<int>> ph;
        for (size_t i : act) {
            if (!phase.empty()) {
                ph.push_back(phase[i]);
            }
            r.push_back(readers[i]);
            f.push_back(frac[i]);
            o.push_back(own[i]);
            w.push_back(win.empty() ? std::numeric_limits<double>::infinity() : win[i]);
            q.push_back(rt.empty() ? 0.0 : rt[i]);
        }
        const auto c = coupled_pace(noc, r, f, o, door_cap, w, q, resp_bytes, ph);
        double dt = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < act.size(); ++j) {
            if (c.pace[j] > 0.0) {
                dt = std::min(dt, left[act[j]] / c.pace[j]);
            }
        }
        if (std::isinf(dt)) {  // nobody progresses (zero paces): leave the rest unfinished
            for (size_t i : act) {
                fin[i] = std::numeric_limits<double>::infinity();
            }
            break;
        }
        std::vector<size_t> nxt;
        for (size_t j = 0; j < act.size(); ++j) {
            const size_t i = act[j];
            left[i] -= c.pace[j] * dt;
            if (left[i] <= 1e-9 * work[i]) {
                fin[i] = t + dt;
            } else {
                nxt.push_back(i);
            }
        }
        t += dt;
        act.swap(nxt);
    }
    return fin;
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
