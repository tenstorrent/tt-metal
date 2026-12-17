// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// door_kresp (N14, PLN): the strip reads' door slowdown with K_RESP responses in flight per door, as a closed form.
//
// What it prices: a factor >= 1 per DRAM door whose strip-read responses share a NoC link with another door's (doors
// with private routes: no entry, factor 1). cost1d::ch_time_us multiplies that bank's channel time by it.
// Mechanism (N14): every strip read of one K row is one response flow (reader core, segment) from its bank's NoC0 door
// along its NoC0 route. A door streams K_RESP = 2 responses at a time (the response class's VC numbers with the dateline
// bit clear at the door's injection); the rest of its queue waits. An active response takes its share of the door's
// channel, d_b = cap[b] / K_b (cap[b]: the bank's channel pseudo-link, bytes / (bytes / chb + requests x req_occ), B per
// AICLK cycle; K_b = min(K_RESP, the door's flows)), and on every NoC link of its route its port-fair share: the link's
// LINK_B water-filled over its input ports' loads, then the port's share over the port's responses. Responses of other
// doors that are active at the same time are its competitors there. A flow's door time is its bytes x E[1 / rate]; the
// door's time is the sum over its flows / K_b; the factor = that / the door's time alone (bytes / cap[b]), floored at 1.
// Which responses are active: each door's active pair is the queue's head pair, taken as a size-biased draw of two flows
// without replacement by bytes (N14's stand-in for the queue order; the doors independent of each other). PLN
// (DESIGN §2.50) replaces N14's 32 seeded samples of it by its expectation, in closed form:
//  - the pair probabilities of the size-biased draw: p_u = bytes_u / the door's bytes, w_u = p_u / (1 - p_u),
//    P{u, v} = p_u w_v + p_v w_u; summed over categories (a link's input ports, or "not on the link"):
//    P(both in c) = S_c W_c - sum_c w p, P(one in c, one in c') = W_c S_c' + W_c' S_c (S, W: the category's sums of p, w);
//    given flow k active, its mate's category: (w_k S_c' + p_k W_c') / pi_k with pi_k = w_k (1 - p_k) + p_k (W - w_k)
//    (S_c', W_c': the category's sums without k);
//  - per link, the exact expectation of 1 / share over the competing doors' states (a sum over the product of their
//    pair distributions: the doors' count vectors convolved; each competing response at its door's channel share);
//  - the flow's E[1 / rate] = the largest of 1 / min(d_b, LINK_B) and its links' E[1 / share] (its bottleneck link in
//    expectation).
// No sampling, no iteration: finite sums, deterministic to the bit. Validated against the sampled form's own expectation
// (512 draws), against the 32-draw default it replaces, and on device data (DESIGN §2.50).
// Units: AICLK cycles and B per cycle; the clock enters only through chb (evaluated on kresp_clock's 0.1 GHz grid).
// P8 (§2.39 step a1) builds the clock-free part once per layout (kresp_prep): flows, routes, banks, the links'
// ports, the doors' count distributions and the mates' categories.

#include "cost1d.hpp"
#include "clock.hpp"
#include "plan_bands.hpp"  // py_round

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ttnn::experimental::prim::automatmul::cost1d {

namespace {

struct Flow {
    int bank;
    XY core;
    int64_t bytes;
};

// _kresp_flows: every (core, segment) strip read of one K row, its NoC0 response route, the banks whose responses
// share a link with another bank's
void kresp_flows(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                 std::vector<Flow>& flows, std::vector<noc::Route>& paths, std::set<int>& coupled) {
    const auto lay = layout(geo, Nt, pcn, w_tb, segs, place, corner);
    if (!lay) {
        throw std::invalid_argument("cost1d::door_kresp: the placement does not fit");
    }
    for (size_t i = 0; i < lay->holder.size(); ++i) {
        const int64_t n0 = int64_t(i) * pcn, n1 = std::min(Nt, int64_t(i + 1) * pcn);
        for (const auto& [c0, wd, b] : segs) {
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + wd);
            if (lo < hi) {
                flows.push_back(Flow{int(b), geo.phys(lay->holder[i]), (hi - lo) * w_tb});
            }
        }
    }
    std::map<noc::Link, std::set<int>> lb;
    for (const auto& f : flows) {
        paths.push_back(noc::route(0, noc::EP_NOC0[f.bank], f.core));
        for (const auto& l : paths.back()) {
            lb[l].insert(f.bank);
        }
    }
    for (const auto& [l, bs] : lb) {
        if (bs.size() > 1) {
            coupled.insert(bs.begin(), bs.end());
        }
    }
}

// input ports of one NoC0 link: a router's west, north and local (injection) inputs; one spare
constexpr size_t KMAXP = 4;
using Cnt = std::array<uint8_t, KMAXP>;

// one door's active pair on one link: per count vector (its active responses per input port), the probability
struct DoorDist {
    int bank = 0;
    std::vector<std::pair<Cnt, double>> d;
};
// one flow on one link: its input port and its door mate's category given it is active (port index, or np: the mate
// is not on this link), with the probability
struct Ask {
    size_t k = 0;
    uint8_t port = 0;
    std::vector<std::pair<uint8_t, double>> mate;
};
struct KLink {
    uint8_t np = 0;
    std::vector<DoorDist> doors;         // the doors with a response on the link, by bank
    std::vector<std::vector<Ask>> asks;  // per door (doors' order), its flows on the link
};

// P8: everything door_kresp reads that does not depend on the clock, once per layout
struct KPrep {
    std::vector<Flow> flows;
    std::vector<int> banks;  // bank_b's insertion order
    std::array<int64_t, 8> bank_b{}, bank_q{};
    bool coupled = false;
    std::vector<std::pair<int, std::vector<size_t>>> by_bank;  // the coupled banks' flows, insertion order
    std::vector<KLink> links;
};

KPrep kresp_prep(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    KPrep P;
    std::set<int> coupled;
    std::vector<noc::Route> paths;
    kresp_flows(geo, Nt, pcn, w_tb, segs, place, corner, P.flows, paths, coupled);
    for (const auto& f : P.flows) {
        if (std::find(P.banks.begin(), P.banks.end(), f.bank) == P.banks.end()) {
            P.banks.push_back(f.bank);
        }
        P.bank_b[f.bank] += f.bytes;
        P.bank_q[f.bank] += 1;
    }
    P.coupled = !coupled.empty();
    if (!P.coupled) {
        return P;
    }
    const size_t nf = P.flows.size();
    std::array<int, 8> slot{};  // bank -> its by_bank index
    slot.fill(-1);
    for (size_t k = 0; k < nf; ++k) {
        const int b = P.flows[k].bank;
        if (!coupled.contains(b)) {
            continue;
        }
        if (slot[size_t(b)] < 0) {
            slot[size_t(b)] = int(P.by_bank.size());
            P.by_bank.emplace_back(b, std::vector<size_t>{});
        }
        P.by_bank[size_t(slot[size_t(b)])].second.push_back(k);
    }
    // the size-biased pair draw's terms per flow: p (its share of its door's bytes) and w = p / (1 - p) (0 when the
    // door has at most K_RESP flows: they are all active)
    std::vector<double> p(nf, 0.0), w(nf, 0.0);
    std::array<double, 8> wsum{};
    for (const auto& [b, ks] : P.by_bank) {
        const double Y = double(P.bank_b[size_t(b)]);
        const bool drawn = ks.size() > size_t(K_RESP);
        for (size_t k : ks) {
            p[k] = double(P.flows[k].bytes) / Y;
            w[k] = drawn ? p[k] / (1.0 - p[k]) : 0.0;
            wsum[size_t(b)] += w[k];
        }
    }
    // the links in first-seen order (coupled flows in by_bank order, each route in order), per link its input ports
    // (the previous link on the route; nullopt: the door's injection) with their flows
    std::map<noc::Link, size_t> at;
    std::vector<std::vector<std::pair<std::optional<noc::Link>, std::vector<size_t>>>> lports;
    for (const auto& [b, ks] : P.by_bank) {
        for (size_t k : ks) {
            std::optional<noc::Link> prev;
            for (const auto& l : paths[k]) {
                auto [it, fresh] = at.emplace(l, lports.size());
                if (fresh) {
                    lports.emplace_back();
                }
                auto& ports = lports[it->second];
                auto pi = std::find_if(ports.begin(), ports.end(), [&](const auto& e) { return e.first == prev; });
                if (pi == ports.end()) {
                    ports.emplace_back(prev, std::vector<size_t>{k});
                } else {
                    pi->second.push_back(k);
                }
                prev = l;
            }
        }
    }
    // links with the same flows by port give the same expectations: one of them is kept
    std::set<std::vector<std::vector<size_t>>> seen;
    std::vector<int> port_of(nf, -1);
    for (const auto& ports : lports) {
        size_t nfl = 0;
        std::vector<std::vector<size_t>> key;
        for (const auto& [q, v] : ports) {
            nfl += v.size();
            auto sv = v;
            std::sort(sv.begin(), sv.end());
            key.push_back(std::move(sv));
        }
        if (nfl < 2) {
            continue;  // a flow alone on a link: its share is min(d_b, LINK_B), the floor door_kresp_impl starts from
        }
        std::sort(key.begin(), key.end());
        if (!seen.insert(key).second) {
            continue;
        }
        if (ports.size() > KMAXP) {
            throw std::logic_error("cost1d::door_kresp: a link with more than 4 input ports");
        }
        KLink L;
        L.np = uint8_t(ports.size());
        const size_t np = ports.size();
        std::vector<int> doors;
        for (size_t q = 0; q < np; ++q) {
            for (size_t k : ports[q].second) {
                port_of[k] = int(q);
                doors.push_back(P.flows[k].bank);
            }
        }
        std::sort(doors.begin(), doors.end());
        doors.erase(std::unique(doors.begin(), doors.end()), doors.end());
        for (int j : doors) {
            const auto& ks = P.by_bank[size_t(slot[size_t(j)])].second;
            // the door's flows by category (input port, or np: not on the link): sums of p, w and w p, and counts
            std::array<double, KMAXP + 1> S{}, W{}, WP{};
            std::array<int, KMAXP + 1> n{};
            for (size_t u : ks) {
                const size_t c = port_of[u] >= 0 ? size_t(port_of[u]) : np;
                S[c] += p[u];
                W[c] += w[u];
                WP[c] += w[u] * p[u];
                n[c] += 1;
            }
            DoorDist dd;
            dd.bank = j;
            if (ks.size() <= size_t(K_RESP)) {  // every flow active
                Cnt cn{};
                for (size_t c = 0; c < np; ++c) {
                    cn[c] = uint8_t(n[c]);
                }
                dd.d.emplace_back(cn, 1.0);
            } else {
                for (size_t a = 0; a <= np; ++a) {
                    for (size_t c = a; c <= np; ++c) {
                        const double pr = a == c ? S[a] * W[a] - WP[a] : W[a] * S[c] + W[c] * S[a];
                        if (!(pr > 0.0)) {
                            continue;
                        }
                        Cnt cn{};
                        if (a < np) {
                            cn[a] += 1;
                        }
                        if (c < np) {
                            cn[c] += 1;
                        }
                        dd.d.emplace_back(cn, pr);
                    }
                }
            }
            std::vector<Ask> asks;
            for (size_t u : ks) {
                if (port_of[u] < 0) {
                    continue;
                }
                Ask a;
                a.k = u;
                a.port = uint8_t(port_of[u]);
                const size_t cu = size_t(port_of[u]);
                if (ks.size() <= size_t(K_RESP)) {
                    for (size_t v : ks) {
                        if (v != u) {
                            a.mate.emplace_back(uint8_t(port_of[v] >= 0 ? size_t(port_of[v]) : np), 1.0);
                        }
                    }
                } else {
                    const double pik = w[u] * (1.0 - p[u]) + p[u] * (wsum[size_t(j)] - w[u]);
                    for (size_t c = 0; c <= np; ++c) {
                        const double Sc = c == cu ? S[c] - p[u] : S[c], Wc = c == cu ? W[c] - w[u] : W[c];
                        const double v = (w[u] * Sc + p[u] * Wc) / pik;
                        if (v > 0.0) {
                            a.mate.emplace_back(uint8_t(c), v);
                        }
                    }
                }
                asks.push_back(std::move(a));
            }
            L.doors.push_back(std::move(dd));
            L.asks.push_back(std::move(asks));
        }
        for (size_t q = 0; q < np; ++q) {
            for (size_t k : ports[q].second) {
                port_of[k] = -1;
            }
        }
        P.links.push_back(std::move(L));
    }
    return P;
}

std::shared_ptr<const KPrep> kresp_prep_ptr(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs,
                                            Place place, bool corner) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool>;
    thread_local std::map<K, std::shared_ptr<const KPrep>> memo;
    K key{geo, Nt, pcn, w_tb, segs, place, corner};
    auto it = memo.find(key);
    if (it != memo.end()) {
        return it->second;
    }
    auto v = std::make_shared<const KPrep>(kresp_prep(geo, Nt, pcn, w_tb, segs, place, corner));
    if (memo.size() >= 1024) {
        memo.clear();
    }
    memo.emplace(std::move(key), v);
    return v;
}

// what an item of demand `own` gets when cap is water-filled over it and the items (count, demand) of `oth` (counts
// may be 0); the items in increasing demand, `own` after equal demands
double wf_share(double cap, double own, const std::pair<double, double>* oth, size_t n) {
    std::array<std::pair<double, double>, KMAXP + 1> it{};
    size_t m = 0;
    double tot = own;
    for (size_t i = 0; i < n; ++i) {
        if (oth[i].first > 0.0) {
            it[m++] = oth[i];
            tot += oth[i].first * oth[i].second;
        }
    }
    if (tot <= cap) {
        return own;
    }
    it[m++] = {1.0, own};
    std::stable_sort(it.begin(), it.begin() + m, [](const auto& a, const auto& b) { return a.second < b.second; });
    double left = cap, cnt = 0.0;
    for (size_t i = 0; i < m; ++i) {
        cnt += it[i].first;
    }
    for (size_t i = 0; i < m; ++i) {
        const double lam = left / cnt;
        if (it[i].second >= lam) {
            return std::min(own, lam);
        }
        left -= it[i].first * it[i].second;
        cnt -= it[i].first;
    }
    return own;
}

// the competing responses' state on one link: per port the count and the load (B per cycle), with its probability
struct LState {
    Cnt n{};
    std::array<double, KMAXP> ld{};
    double p = 0.0;
};

// one coupled door's time for one K row (AICLK cycles): T, at least its time alone t = bytes / cap
struct DoorT {
    int bank;
    double T, t;
};

std::vector<DoorT> door_kresp_impl(const KPrep& P, std::optional<double> f) {
    const double chb = f ? noc::ch_bclk(*f) : DOOR_REF_BCLK;
    const auto& flows = P.flows;
    std::array<double, 8> cap{}, t{}, d{}, kb{};
    // each bank's channel pseudo-link (its bytes over bytes / chb + requests x req_occ) and its time alone
    for (int b : P.banks) {
        const double bb = double(P.bank_b[b]), bq = double(P.bank_q[b]);
        cap[b] = bb / (bb / chb + bq * req_occ(bb / bq, chb));
    }
    for (int b : P.banks) {
        t[b] = double(P.bank_b[b]) / cap[b];
    }
    if (!P.coupled) {
        return {};
    }
    for (const auto& [b, ks] : P.by_bank) {
        kb[size_t(b)] = double(std::min<size_t>(K_RESP, ks.size()));
        d[size_t(b)] = cap[size_t(b)] / kb[size_t(b)];  // an active response's channel share
    }
    // E[1 / rate] per flow: at least its channel share's, and a link's whole capacity (every route has a link)
    std::vector<double> einv(flows.size(), 0.0);
    for (const auto& [b, ks] : P.by_bank) {
        for (size_t k : ks) {
            einv[k] = 1.0 / std::min(d[size_t(b)], noc::LINK_B);
        }
    }
    std::vector<LState> st, nx;
    for (const auto& L : P.links) {
        const size_t np = L.np, nd = L.doors.size();
        for (size_t bi = 0; bi < nd; ++bi) {
            if (L.asks[bi].empty()) {
                continue;
            }
            // the other doors' responses on the link: their count vectors convolved, each response at its door's d
            st.assign(1, LState{});
            st[0].p = 1.0;
            for (size_t j = 0; j < nd; ++j) {
                if (j == bi) {
                    continue;
                }
                const double dj = d[size_t(L.doors[j].bank)];
                nx.clear();
                for (const auto& s : st) {
                    for (const auto& [cn, pj] : L.doors[j].d) {
                        LState x = s;
                        for (size_t q = 0; q < np; ++q) {
                            x.n[q] = uint8_t(x.n[q] + cn[q]);
                            x.ld[q] += double(cn[q]) * dj;
                        }
                        x.p = s.p * pj;
                        nx.push_back(x);
                    }
                }
                // equal states merged (sorted by counts, then loads: a fixed order, so the sums are reproducible)
                std::sort(nx.begin(), nx.end(), [](const LState& a, const LState& b) {
                    return std::tie(a.n, a.ld, a.p) < std::tie(b.n, b.ld, b.p);
                });
                st.clear();
                for (const auto& x : nx) {
                    if (!st.empty() && st.back().n == x.n && st.back().ld == x.ld) {
                        st.back().p += x.p;
                    } else {
                        st.push_back(x);
                    }
                }
            }
            const double db = d[size_t(L.doors[bi].bank)];
            for (const auto& a : L.asks[bi]) {
                double e = 0.0;
                for (const auto& s : st) {
                    for (const auto& [c, pm] : a.mate) {
                        Cnt n = s.n;
                        auto ld = s.ld;
                        if (c < np) {
                            n[c] = uint8_t(n[c] + 1);
                            ld[c] += db;
                        }
                        const double own_n = double(n[a.port]), own_l = ld[a.port];
                        // the port's share: LINK_B water-filled over the ports (the own port's demand: this response
                        // and its port's others)
                        std::array<std::pair<double, double>, KMAXP> po{};
                        size_t m = 0;
                        for (size_t q = 0; q < np; ++q) {
                            if (q != a.port && ld[q] > 0.0) {
                                po[m++] = {1.0, ld[q]};
                            }
                        }
                        const double ps = wf_share(noc::LINK_B, db + own_l, po.data(), m);
                        // this response's share of its port's
                        const std::pair<double, double> in{own_n, own_n > 0.0 ? own_l / own_n : 0.0};
                        const double sh = wf_share(ps, db, &in, own_n > 0.0 ? 1 : 0);
                        e += s.p * pm / sh;
                    }
                }
                einv[a.k] = std::max(einv[a.k], e);
            }
        }
    }
    std::vector<DoorT> out;
    for (const auto& [b, ks] : P.by_bank) {
        double s = 0.0;
        for (size_t i = 0; i < ks.size(); ++i) {
            const double sh = double(flows[ks[i]].bytes) * einv[ks[i]];
            s = i == 0 ? sh : s + sh;
        }
        out.push_back(DoorT{b, std::max(t[b], s / kb[size_t(b)]), t[b]});
    }
    return out;
}

}  // namespace

// the program's clock rounded to the KRESP_F_STEP grid within [F_MIN, F_MAX] (N15: the channel moves 63.3 GB/s at any
// clock, so a door offers more B per AICLK cycle at a lower clock; DESIGN §2.18 N15)
double kresp_clock(double f) {
    const double g = std::nearbyint(f / KRESP_F_STEP) * KRESP_F_STEP;  // round half to even, as Python's round
    return cost::py_round(std::min(std::max(g, clk::F_MIN), clk::F_MAX), 3);
}

// PLN2 (DESIGN.md 2.51): the KRESP_F_STEP grid point at or below (up = false) / at or above (up = true) f, within
// [F_MIN, F_MAX] (F_MAX itself a grid point, as kresp_clock's clamp makes it); f taken to the kHz
double kresp_grid(double f, bool up) {
    const double x = std::nearbyint(f * 1e6) / (KRESP_F_STEP * 1e6);
    const double n = up ? std::ceil(x - 1e-9) : std::floor(x + 1e-9);
    return cost::py_round(std::min(std::max(n * KRESP_F_STEP, clk::F_MIN), clk::F_MAX), 3);
}

namespace {
// The doors' times at a kresp_clock grid point, made non-increasing in AICLK cycles as the clock falls (PLN, DESIGN
// §2.50; FIT's trace, 2026-12-17). The links' capacity is LINK_B per AICLK cycle at every clock and a channel serves
// more bytes per AICLK cycle at a lower clock (CH_GBPS / f), so any schedule of the K row's responses that is feasible
// at a clock f' stays feasible at every f < f': a door's time in cycles cannot rise as f falls. The expectation above
// is stationary (each competing door's active pair present all the time, at its channel share): at a lower clock the
// competitors offer more bytes per cycle and its shares fall, though they then finish sooner and leave the links (the
// stationary form cannot see that). So T(f) = min(T_stationary(f), T(the next grid point up)), down from F_MAX.
std::shared_ptr<const std::vector<DoorT>> door_times(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb,
                                                     const Segs& segs, Place place, bool corner,
                                                     std::optional<double> f) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, std::optional<double>>;
    thread_local std::map<K, std::shared_ptr<const std::vector<DoorT>>> memo;
    const K key{geo, Nt, pcn, w_tb, segs, place, corner, f};
    auto it = memo.find(key);
    if (it != memo.end()) {
        return it->second;
    }
    auto v = door_kresp_impl(*kresp_prep_ptr(geo, Nt, pcn, w_tb, segs, place, corner), f);
    if (f) {
        const double up = kresp_clock(std::min(*f + KRESP_F_STEP, clk::F_MAX));
        if (up > *f) {
            const auto hi = door_times(geo, Nt, pcn, w_tb, segs, place, corner, up);
            for (size_t i = 0; i < v.size(); ++i) {  // the same KPrep: the same banks in the same order
                v[i].T = std::min(v[i].T, (*hi)[i].T);
            }
        }
    }
    auto sp = std::make_shared<const std::vector<DoorT>>(std::move(v));
    if (memo.size() >= 8192) {
        memo.clear();
    }
    memo.emplace(key, sp);
    return sp;
}
}  // namespace

std::vector<std::pair<int, double>> door_kresp(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
    std::optional<double> f) {
    std::vector<std::pair<int, double>> out;
    for (const auto& d : *door_times(geo, Nt, pcn, w_tb, segs, place, corner, f)) {
        out.emplace_back(d.bank, std::max(1.0, d.T / d.t));
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
