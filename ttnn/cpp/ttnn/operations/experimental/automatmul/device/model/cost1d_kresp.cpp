// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mode1d._kresp_flows / door_kresp (N14): the strip reads' door slowdown with K_RESP responses in flight per
// door, the coupled doors' active flows drawn by bytes (KRESP_SAMPLES states from CPython's random.Random(1):
// MT19937 seeded by init_by_array([1]), random() = genrand_res53, choices() = bisect_right over the accumulated
// weights). Kept apart from cost1d.cpp: it is to be replaced by an analytic form.

#include "cost1d.hpp"
#include "clock.hpp"
#include "plan_bands.hpp"  // py_round
#include "../amm_debug.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <optional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ttnn::experimental::prim::automatmul::cost1d {

namespace {

// P7: AMM_DEBUG KRESP=rr prices the doors by the round-robin order (door_kresp_impl); default: the Monte Carlo
bool kresp_rr() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("KRESP", "") == "rr";
        gen = g;
    }
    return on;
}

// CPython's Mersenne Twister (Modules/_randommodule.c)
class PyRandom {
public:
    explicit PyRandom(uint32_t seed) {  // random.seed(int): init_by_array with abs(seed)'s 32-bit words
        const uint32_t key[1] = {seed};
        init_by_array(key, 1);
    }
    double random() {  // genrand_res53
        const uint32_t a = genrand() >> 5, b = genrand() >> 6;
        return (double(a) * 67108864.0 + double(b)) * (1.0 / 9007199254740992.0);
    }
    // random.choices(range(len(weights)), weights=weights)[0]
    size_t choice(const std::vector<double>& weights) {
        std::vector<double> cum;
        double acc = 0.0;
        for (size_t i = 0; i < weights.size(); ++i) {
            acc = i == 0 ? weights[0] : acc + weights[i];
            cum.push_back(acc);
        }
        const double total = cum.back() + 0.0;
        if (!(total > 0.0)) {
            throw std::invalid_argument("door_kresp: total of weights must be greater than zero");
        }
        const double x = random() * total;
        const size_t hi = cum.size() - 1;
        return size_t(std::upper_bound(cum.begin(), cum.begin() + hi, x) - cum.begin());
    }

private:
    static constexpr int N = 624, M = 397;
    uint32_t mt_[N];
    int mti_ = N + 1;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (mti_ = 1; mti_ < N; ++mti_) {
            mt_[mti_] = 1812433253U * (mt_[mti_ - 1] ^ (mt_[mti_ - 1] >> 30)) + uint32_t(mti_);
        }
    }
    void init_by_array(const uint32_t* key, size_t len) {
        init_genrand(19650218U);
        size_t i = 1, j = 0;
        for (size_t k = (size_t(N) > len ? size_t(N) : len); k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + key[j] + uint32_t(j);
            ++i;
            ++j;
            if (i >= size_t(N)) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
            if (j >= len) {
                j = 0;
            }
        }
        for (size_t k = N - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - uint32_t(i);
            ++i;
            if (i >= size_t(N)) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000U;
    }
    uint32_t genrand() {
        static constexpr uint32_t mag01[2] = {0x0U, 0x9908b0dfU};
        constexpr uint32_t UPPER = 0x80000000U, LOWER = 0x7fffffffU;
        uint32_t y;
        if (mti_ >= N) {
            int kk = 0;
            for (; kk < N - M; ++kk) {
                y = (mt_[kk] & UPPER) | (mt_[kk + 1] & LOWER);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & UPPER) | (mt_[kk + 1] & LOWER);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt_[N - 1] & UPPER) | (mt_[0] & LOWER);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            mti_ = 0;
        }
        y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }
};

struct Flow {
    int bank;
    XY core;
    int64_t bytes;
    int reader = 0;  // P7: the reader (holder) index: the order its requests reach the doors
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
                flows.push_back(Flow{int(b), geo.phys(lay->holder[i]), (hi - lo) * w_tb, int(i)});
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

// N15: the links of door_kresp's flows ks (each with its bank's channel pseudo-link first) as port-fair constraints
// (capacity, the flows entering by each input port); links with the same capacity and the same flows by port are one
// constraint (_kresp_constraints: first occurrence order, ports as sorted tuples of sorted flow ids)
struct Cons {
    double c = 0;
    std::vector<std::vector<size_t>> grp;
};

std::vector<Cons> kresp_constraints(
    const std::vector<noc::Route>& paths, const std::vector<Flow>& flows, const std::vector<size_t>& ks,
    const noc::Caps& caps) {
    std::vector<noc::Link> order;
    std::map<noc::Link, std::vector<std::pair<std::optional<noc::Link>, std::vector<size_t>>>> at;
    for (size_t k : ks) {
        std::optional<noc::Link> prev;  // nullopt: "src"
        noc::Route full{noc::Link::ch(flows[k].bank)};
        full.insert(full.end(), paths[k].begin(), paths[k].end());
        for (const auto& l : full) {
            auto it = at.find(l);
            if (it == at.end()) {
                order.push_back(l);
                it = at.emplace(l, std::vector<std::pair<std::optional<noc::Link>, std::vector<size_t>>>{}).first;
            }
            auto& ports = it->second;
            auto pi = std::find_if(ports.begin(), ports.end(), [&](const auto& e) { return e.first == prev; });
            if (pi == ports.end()) {
                ports.emplace_back(prev, std::vector<size_t>{k});
            } else {
                pi->second.push_back(k);
            }
            prev = l;
        }
    }
    std::vector<Cons> out;
    std::set<std::pair<double, std::vector<std::vector<size_t>>>> seen;
    for (const auto& l : order) {
        std::vector<std::vector<size_t>> grp;
        for (const auto& [port, v] : at.at(l)) {
            auto sv = v;
            std::sort(sv.begin(), sv.end());
            grp.push_back(sv);
        }
        std::sort(grp.begin(), grp.end());
        const double c = caps.at(l);
        if (seen.insert({c, grp}).second) {
            out.push_back(Cons{c, grp});
        }
    }
    return out;
}

// N15 _pf_cons: _noc.portfair's fixed point on the reduced constraints for the active flows act (every flow asking
// for everything): round robin between a constraint's input ports, then between one port's flows, damped from LINK_B
// (PSF: the same iteration on dense per-flow arrays instead of std::map per round: the same operations in the same
// order, the same rates)
std::map<size_t, double> pf_cons(const std::vector<Cons>& cons, const std::vector<size_t>& act, int iters = 40,
                                 double tol = 1e-3) {
    size_t nmax = 0;
    for (size_t f : act) {
        nmax = std::max(nmax, f + 1);
    }
    std::vector<char> a(nmax, 0);
    for (size_t f : act) {
        a[f] = 1;
    }
    std::vector<std::pair<double, std::vector<std::vector<size_t>>>> lk;
    for (const auto& [c, grp] : cons) {
        std::vector<std::vector<size_t>> g;
        for (const auto& p : grp) {
            std::vector<size_t> q;
            for (size_t f : p) {
                if (f < nmax && a[f]) {
                    q.push_back(f);
                }
            }
            if (!q.empty()) {
                g.push_back(q);
            }
        }
        if (!g.empty()) {
            lk.emplace_back(c, g);
        }
    }
    std::vector<double> r(nmax, 0.0), offer(nmax, 0.0);
    for (size_t f : act) {
        r[f] = noc::LINK_B;
    }
    std::vector<double> tot, others, ov;
    std::vector<std::pair<double, size_t>> rs;
    for (int it = 0; it < iters; ++it) {
        for (size_t f : act) {
            offer[f] = 1e18;
        }
        for (const auto& [c, ports] : lk) {
            if (ports.size() == 1 && ports[0].size() == 1) {
                const size_t f0 = ports[0][0];
                if (c < offer[f0]) {
                    offer[f0] = c;
                }
                continue;
            }
            tot.clear();
            for (const auto& fl : ports) {
                double sm = 0;
                for (size_t g : fl) {
                    sm += r[g];
                }
                tot.push_back(sm);
            }
            for (size_t i = 0; i < ports.size(); ++i) {
                const auto& fl = ports[i];
                others.clear();
                for (size_t j = 0; j < tot.size(); ++j) {
                    if (j != i) {
                        others.push_back(tot[j]);
                    }
                }
                std::sort(others.begin(), others.end());
                const double ps = noc::level(c, others);
                if (fl.size() == 1) {
                    if (ps < offer[fl[0]]) {
                        offer[fl[0]] = ps;
                    }
                    continue;
                }
                rs.clear();
                for (size_t g : fl) {
                    rs.emplace_back(r[g], g);
                }
                std::sort(rs.begin(), rs.end());
                for (size_t f : fl) {
                    ov.clear();
                    for (const auto& [v, g] : rs) {
                        if (g != f) {
                            ov.push_back(v);
                        }
                    }
                    const double wv = noc::level(ps, ov);
                    if (wv < offer[f]) {
                        offer[f] = wv;
                    }
                }
            }
        }
        double dmax = 0;
        bool first = true;
        for (size_t f : act) {
            const double nw = 0.5 * r[f] + 0.5 * offer[f];
            const double d = std::abs(nw - r[f]);
            dmax = first ? d : std::max(dmax, d);
            first = false;
            offer[f] = nw;  // (the new rate; r is replaced after the round, as the map version did)
        }
        for (size_t f : act) {
            r[f] = offer[f];
        }
        if (dmax < tol) {
            break;
        }
    }
    std::map<size_t, double> out;
    for (size_t f : act) {
        out[f] = r[f];
    }
    return out;
}

std::vector<std::pair<int, double>> door_kresp_impl(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
    std::optional<double> f) {
    const double chb = f ? noc::ch_bclk(*f) : DOOR_REF_BCLK;
    std::vector<Flow> flows;
    std::vector<noc::Route> paths;
    std::set<int> coupled;
    kresp_flows(geo, Nt, pcn, w_tb, segs, place, corner, flows, paths, coupled);
    std::vector<int> banks;  // bank_b's insertion order
    std::map<int, int64_t> bank_b, bank_q;
    for (const auto& f : flows) {
        if (!bank_b.contains(f.bank)) {
            banks.push_back(f.bank);
        }
        bank_b[f.bank] += f.bytes;
        bank_q[f.bank] += 1;
    }
    std::map<int, double> cap, t;
    for (int b : banks) {
        const double bb = double(bank_b[b]), bq = double(bank_q[b]);
        cap[b] = bb / (bb / chb + bq * req_occ(bb / bq, chb));
    }
    for (int b : banks) {
        t[b] = double(bank_b[b]) / cap[b];
    }
    if (coupled.empty()) {
        return {};
    }
    std::vector<std::pair<int, std::vector<size_t>>> by_bank;  // insertion order
    for (size_t k = 0; k < flows.size(); ++k) {
        const int b = flows[k].bank;
        if (!coupled.contains(b)) {
            continue;
        }
        auto it = std::find_if(by_bank.begin(), by_bank.end(), [&](const auto& e) { return e.first == b; });
        if (it == by_bank.end()) {
            by_bank.emplace_back(b, std::vector<size_t>{k});
        } else {
            it->second.push_back(k);
        }
    }
    noc::Caps caps;  // _LinkCaps: the channels' pseudo-links, LINK_B elsewhere
    for (int b : banks) {
        caps.special[noc::Link::ch(b)] = cap[b];
    }
    std::vector<size_t> all_ks;
    for (const auto& [b, ks] : by_bank) {
        all_ks.insert(all_ks.end(), ks.begin(), ks.end());
    }
    if (kresp_rr()) {
        // P7 (DESIGN.md 2.38): the order the requests reach the doors. The readers issue their strip rows in turn, so
        // each door's queue round-robins over its readers in reader order and serves K_RESP of them at a time; with
        // every door fed by the same issue sweep, the doors' active responses at sweep phase s are the first K_RESP
        // queued flows of readers >= s (cyclically). The phases are the readers; each distinct active set is solved
        // once by rule R (the channel pseudo-link first, LINK_B on every link), and a flow's door time is its bytes
        // over its rate averaged over the phases it is active in (each phase one turn of the sweep)
        int nrd = 0;
        for (const auto& fl : flows) {
            nrd = std::max(nrd, fl.reader + 1);
        }
        std::vector<double> inv(flows.size(), 0.0);
        std::vector<int64_t> cnt(flows.size(), 0);
        std::map<std::vector<size_t>, std::vector<double>> solved;
        for (int s0 = 0; s0 < nrd; ++s0) {
            std::vector<size_t> act;
            for (const auto& [b, ks] : by_bank) {
                // ks is in reader order (flows are built reader by reader); the queue from phase s0 on
                std::vector<size_t> q;
                for (size_t k : ks) {
                    if (flows[k].reader >= s0) {
                        q.push_back(k);
                    }
                }
                for (size_t k : ks) {
                    if (flows[k].reader < s0) {
                        q.push_back(k);
                    }
                }
                for (size_t i = 0; i < std::min<size_t>(K_RESP, q.size()); ++i) {
                    act.push_back(q[i]);
                }
            }
            std::sort(act.begin(), act.end());
            auto it = solved.find(act);
            if (it == solved.end()) {
                noc::Flows fl;
                for (size_t k : act) {
                    noc::Route rt{noc::Link::ch(flows[k].bank)};
                    rt.insert(rt.end(), paths[k].begin(), paths[k].end());
                    fl.emplace_back(std::move(rt), 1e9);
                }
                it = solved.emplace(act, noc::rule_r(fl, caps)).first;
            }
            for (size_t i = 0; i < act.size(); ++i) {
                inv[act[i]] += 1.0 / it->second[i];
                cnt[act[i]] += 1;
            }
        }
        std::vector<std::pair<int, double>> out;
        for (const auto& [b, ks] : by_bank) {
            double sm = 0.0;
            for (size_t k : ks) {
                sm += double(flows[k].bytes) * (cnt[k] ? inv[k] / double(cnt[k]) : 1.0 / cap[flows[k].bank]);
            }
            out.emplace_back(b, std::max(1.0, sm / double(std::min<size_t>(K_RESP, ks.size())) / t[b]));
        }
        return out;
    }
    const auto cons = kresp_constraints(paths, flows, all_ks, caps);
    PyRandom rnd(1);
    std::vector<double> share(flows.size(), 0.0);
    for (const auto& [b, ks] : by_bank) {
        for (size_t k : ks) {
            share[k] = double(flows[k].bytes);
        }
    }
    for (int pass = 0; pass < KRESP_PASSES; ++pass) {
        std::vector<double> inv(flows.size(), 0.0);
        std::vector<int64_t> cnt(flows.size(), 0);
        for (int s = 0; s < KRESP_SAMPLES; ++s) {
            std::vector<size_t> act;
            for (const auto& [b, ks] : by_bank) {
                std::vector<size_t> pool = ks;
                std::vector<double> ws;
                for (size_t k : ks) {
                    ws.push_back(share[k]);
                }
                const size_t q_n = std::min<size_t>(K_RESP, pool.size());
                for (size_t q = 0; q < q_n; ++q) {
                    const size_t j = rnd.choice(ws);
                    act.push_back(pool[j]);
                    pool.erase(pool.begin() + j);
                    ws.erase(ws.begin() + j);
                }
            }
            const auto r = pf_cons(cons, act);
            for (size_t k : act) {
                inv[k] += 1.0 / r.at(k);
                cnt[k] += 1;
            }
        }
        for (const auto& [b, ks] : by_bank) {
            for (size_t k : ks) {
                share[k] = double(flows[k].bytes) *
                           (cnt[k] ? inv[k] / double(cnt[k]) : 1.0 / cap[flows[k].bank]);
            }
        }
    }
    std::vector<std::pair<int, double>> out;
    for (const auto& [b, ks] : by_bank) {
        double s = 0.0;
        for (size_t i = 0; i < ks.size(); ++i) {
            s = i == 0 ? share[ks[0]] : s + share[ks[i]];
        }
        out.emplace_back(b, std::max(1.0, s / double(std::min<size_t>(K_RESP, ks.size())) / t[b]));
    }
    return out;
}

}  // namespace

double kresp_clock(double f) {
    const double g = std::nearbyint(f / KRESP_F_STEP) * KRESP_F_STEP;  // round half to even, as Python's round
    return cost::py_round(std::min(std::max(g, clk::F_MIN), clk::F_MAX), 3);
}

std::vector<std::pair<int, double>> door_kresp(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
    std::optional<double> f) {
    using K = std::tuple<Geo, int64_t, int64_t, int64_t, Segs, Place, bool, std::optional<double>>;
    thread_local std::map<K, std::shared_ptr<const std::vector<std::pair<int, double>>>> memo;
    const K key{geo, Nt, pcn, w_tb, segs, place, corner, f};
    auto it = memo.find(key);
    if (it != memo.end()) {
        return *it->second;
    }
    auto v = std::make_shared<const std::vector<std::pair<int, double>>>(
        door_kresp_impl(geo, Nt, pcn, w_tb, segs, place, corner, f));
    if (memo.size() >= 8192) {
        memo.clear();
    }
    memo.emplace(key, v);
    return *v;
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
