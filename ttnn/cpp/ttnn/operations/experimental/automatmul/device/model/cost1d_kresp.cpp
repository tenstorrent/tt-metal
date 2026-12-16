// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mode1d._kresp_flows / door_kresp (N14): the strip reads' door slowdown with K_RESP responses in flight per
// door, the coupled doors' active flows drawn by bytes (KRESP_SAMPLES states from CPython's random.Random(1):
// MT19937 seeded by init_by_array([1]), random() = genrand_res53, choices() = bisect_right over the accumulated
// weights). Kept apart from cost1d.cpp: it is to be replaced by an analytic form.
//
// What it prices: a factor >= 1 per DRAM door whose strip-read responses share a NoC link with another door's (doors
// with private routes: no entry, factor 1). cost1d::ch_time_us multiplies that bank's channel time by it.
// Structure: each bank is a channel pseudo-link of cap = bytes / (bytes / chb + requests x req_occ) (B per AICLK cycle,
// chb = noc::CH_GBPS / f); each NoC link carries LINK_B. A door streams K_RESP = 2 responses at a time (N14), so per
// sampled state the active flows are K_RESP per coupled door, drawn by bytes; that state's port-fair rates come from
// pf_solve (noc::portfair's per-port iteration on the reduced constraints, N12 / N15). A flow's door time is its
// bytes x E[1 / rate] over the states it is active in; the factor = (sum over the door's flows) / K_RESP / the door's
// alone time t[b], floored at 1.
// Units: AICLK cycles and B per cycle; the clock enters only through chb (evaluated on kresp_clock's 0.1 GHz grid).
// Provenance: K_RESP and the form are N14's stamps (DESIGN §2.18 N14: per-door block times within the measured spread
// on near layouts, still 9-12 % light on blind's gating door, §4 N14-2). The Monte Carlo over 32 seeded draws by bytes
// is a modelling / numerics choice, not a fit. P7 (§2.38) offers a deterministic round-robin form (KRESP=rr), not the
// default. P8 (§2.39 step a1) builds the clock-free part once per layout.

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
// Debug hook KRESP (_debug.py): "rr" selects the deterministic round-robin door order; default the sampled form
// (DESIGN §2.38; A / B only). Read once per debug::set generation, per thread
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
// constraint (_kresp_constraints: first occurrence order, ports as sorted tuples of sorted flow ids).
// P8: the capacity kept symbolic (cap: the bank of a channel pseudo-link, -1 for LINK_B) so that the constraints are
// built once per layout; two links merged by the value only when their banks' caps coincide give the same offers
// twice, so the solve's minima are the same
struct Cons {
    int cap = -1;
    std::vector<std::vector<size_t>> grp;
};

std::vector<Cons> kresp_constraints(const std::vector<noc::Route>& paths, const std::vector<Flow>& flows,
                                    const std::vector<size_t>& ks) {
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
    std::set<std::pair<int, std::vector<std::vector<size_t>>>> seen;
    for (const auto& l : order) {
        std::vector<std::vector<size_t>> grp;
        for (const auto& [port, v] : at.at(l)) {
            auto sv = v;
            std::sort(sv.begin(), sv.end());
            grp.push_back(sv);
        }
        std::sort(grp.begin(), grp.end());
        const int c = l.kind == noc::Link::Channel ? l.v : -1;
        if (seen.insert({c, grp}).second) {
            out.push_back(Cons{c, grp});
        }
    }
    return out;
}

// N15 _pf_cons's reduced constraints for one draw's active flows, as dense arrays (P8: built once per layout). The
// flows are numbered by their place in the draw; a port lists its flows in increasing flow id (the order the sums
// take them in)
struct Draw {
    std::vector<size_t> act;    // the draw's flows, in draw order
    std::vector<int> ccap;      // per constraint: its cap (bank, or -1: LINK_B)
    std::vector<uint32_t> cp;   // per constraint: its first port (ncons + 1 entries)
    std::vector<uint32_t> pf;   // per port: its first flow in fl (nports + 1 entries)
    std::vector<uint32_t> fl;   // the ports' flows (draw positions)
};

Draw compile_draw(const std::vector<Cons>& cons, std::vector<size_t> act) {
    Draw d;
    size_t nmax = 0;
    for (size_t f : act) {
        nmax = std::max(nmax, f + 1);
    }
    std::vector<int> pos(nmax, -1);
    for (size_t i = 0; i < act.size(); ++i) {
        pos[act[i]] = int(i);
    }
    d.cp.push_back(0);
    d.pf.push_back(0);
    for (const auto& [c, grp] : cons) {
        size_t np = 0;
        for (const auto& p : grp) {
            size_t nq = 0;
            for (size_t f : p) {
                if (f < nmax && pos[f] >= 0) {
                    d.fl.push_back(uint32_t(pos[f]));
                    ++nq;
                }
            }
            if (nq) {
                d.pf.push_back(uint32_t(d.fl.size()));
                ++np;
            }
        }
        if (np) {
            d.ccap.push_back(c);
            d.cp.push_back(uint32_t(d.pf.size() - 1));
        }
    }
    d.act = std::move(act);
    return d;
}

// water-filling (noc::level) on a sorted array
inline double level_n(double cap, const double* others, size_t k) {
    double left = cap;
    const size_t n = k + 1;
    for (size_t i = 0; i < k; ++i) {
        const double share = left / static_cast<double>(n - i);
        if (others[i] >= share) {
            return share;
        }
        left -= others[i];
    }
    return left;
}

inline void sort_small(double* v, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        const double x = v[i];
        size_t j = i;
        for (; j > 0 && v[j - 1] > x; --j) {
            v[j] = v[j - 1];
        }
        v[j] = x;
    }
}

// N15 _pf_cons: _noc.portfair's fixed point on the reduced constraints for the draw's flows (every flow asking for
// everything): round robin between a constraint's input ports, then between one port's flows, damped from LINK_B.
// The same operations in the same order as the per-round std::map form (PSF) and its dense form, so the same rates.
// r: the rates by draw position
void pf_solve(const Draw& d, const double* capv, std::vector<double>& r, int iters = 40, double tol = 1e-3) {
    const size_t m = d.act.size();
    r.assign(m, noc::LINK_B);
    thread_local std::vector<double> offer, tot, buf;
    offer.resize(m);
    const size_t nc = d.ccap.size();
    for (int it = 0; it < iters; ++it) {
        for (size_t f = 0; f < m; ++f) {
            offer[f] = 1e18;
        }
        for (size_t ci = 0; ci < nc; ++ci) {
            const double c = d.ccap[ci] < 0 ? noc::LINK_B : capv[d.ccap[ci]];
            const uint32_t p0 = d.cp[ci], p1 = d.cp[ci + 1];
            if (p1 - p0 == 1 && d.pf[p0 + 1] - d.pf[p0] == 1) {
                const uint32_t f0 = d.fl[d.pf[p0]];
                if (c < offer[f0]) {
                    offer[f0] = c;
                }
                continue;
            }
            const size_t np = p1 - p0;
            tot.resize(np);
            for (size_t i = 0; i < np; ++i) {
                double sm = 0;
                for (uint32_t q = d.pf[p0 + i]; q < d.pf[p0 + i + 1]; ++q) {
                    sm += r[d.fl[q]];
                }
                tot[i] = sm;
            }
            for (size_t i = 0; i < np; ++i) {
                const uint32_t q0 = d.pf[p0 + i], q1 = d.pf[p0 + i + 1];
                buf.resize(np + (q1 - q0));
                double* others = buf.data();
                size_t k = 0;
                for (size_t j = 0; j < np; ++j) {
                    if (j != i) {
                        others[k++] = tot[j];
                    }
                }
                sort_small(others, k);
                const double ps = level_n(c, others, k);
                if (q1 - q0 == 1) {
                    if (ps < offer[d.fl[q0]]) {
                        offer[d.fl[q0]] = ps;
                    }
                    continue;
                }
                double* ov = buf.data() + np;
                for (uint32_t q = q0; q < q1; ++q) {
                    const uint32_t f = d.fl[q];
                    size_t kk = 0;
                    for (uint32_t qq = q0; qq < q1; ++qq) {
                        if (qq != q) {
                            ov[kk++] = r[d.fl[qq]];
                        }
                    }
                    sort_small(ov, kk);
                    const double wv = level_n(ps, ov, kk);
                    if (wv < offer[f]) {
                        offer[f] = wv;
                    }
                }
            }
        }
        double dmax = 0;
        bool first = true;
        for (size_t f = 0; f < m; ++f) {
            const double nw = 0.5 * r[f] + 0.5 * offer[f];
            const double dd = std::abs(nw - r[f]);
            dmax = first ? dd : std::max(dmax, dd);
            first = false;
            offer[f] = nw;
        }
        for (size_t f = 0; f < m; ++f) {
            r[f] = offer[f];
        }
        if (dmax < tol) {
            break;
        }
    }
}

// P8: everything door_kresp reads that does not depend on the clock, once per layout: the flows and their routes, the
// banks' bytes and requests, the coupled banks' flows, the symbolic constraints and the KRESP_SAMPLES draws (drawn by
// bytes: with KRESP_PASSES = 1 the draws' weights are the flows' bytes, not their rates)
static_assert(KRESP_PASSES == 1, "door_kresp's draws are clock-independent only with one pass");
struct KPrep {
    std::vector<Flow> flows;
    std::vector<noc::Route> paths;
    std::vector<int> banks;  // bank_b's insertion order
    std::array<int64_t, 8> bank_b{}, bank_q{};
    bool coupled = false;
    std::vector<std::pair<int, std::vector<size_t>>> by_bank;  // insertion order
    std::vector<Draw> draws;
};

KPrep kresp_prep(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner) {
    KPrep P;
    std::set<int> coupled;
    kresp_flows(geo, Nt, pcn, w_tb, segs, place, corner, P.flows, P.paths, coupled);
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
    for (size_t k = 0; k < P.flows.size(); ++k) {
        const int b = P.flows[k].bank;
        if (!coupled.contains(b)) {
            continue;
        }
        auto it = std::find_if(P.by_bank.begin(), P.by_bank.end(), [&](const auto& e) { return e.first == b; });
        if (it == P.by_bank.end()) {
            P.by_bank.emplace_back(b, std::vector<size_t>{k});
        } else {
            it->second.push_back(k);
        }
    }
    std::vector<size_t> all_ks;
    for (const auto& [b, ks] : P.by_bank) {
        all_ks.insert(all_ks.end(), ks.begin(), ks.end());
    }
    const auto cons = kresp_constraints(P.paths, P.flows, all_ks);
    PyRandom rnd(1);
    for (int s = 0; s < KRESP_SAMPLES; ++s) {
        std::vector<size_t> act;
        for (const auto& [b, ks] : P.by_bank) {
            std::vector<size_t> pool = ks;
            std::vector<double> ws;
            for (size_t k : ks) {
                ws.push_back(double(P.flows[k].bytes));
            }
            const size_t q_n = std::min<size_t>(K_RESP, pool.size());
            for (size_t q = 0; q < q_n; ++q) {
                const size_t j = rnd.choice(ws);
                act.push_back(pool[j]);
                pool.erase(pool.begin() + j);
                ws.erase(ws.begin() + j);
            }
        }
        P.draws.push_back(compile_draw(cons, std::move(act)));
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

std::vector<std::pair<int, double>> door_kresp_impl(const KPrep& P, std::optional<double> f) {
    const double chb = f ? noc::ch_bclk(*f) : DOOR_REF_BCLK;
    const auto& flows = P.flows;
    std::array<double, 8> cap{}, t{};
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
    const auto& by_bank = P.by_bank;
    if (kresp_rr()) {
        // P7 (DESIGN.md 2.38): the order the requests reach the doors. The readers issue their strip rows in turn, so
        // each door's queue round-robins over its readers in reader order and serves K_RESP of them at a time; with
        // every door fed by the same issue sweep, the doors' active responses at sweep phase s are the first K_RESP
        // queued flows of readers >= s (cyclically). The phases are the readers; each distinct active set is solved
        // once by rule R (the channel pseudo-link first, LINK_B on every link), and a flow's door time is its bytes
        // over its rate averaged over the phases it is active in (each phase one turn of the sweep)
        noc::Caps caps;  // _LinkCaps: the channels' pseudo-links, LINK_B elsewhere
        for (int b : P.banks) {
            caps.special[noc::Link::ch(b)] = cap[b];
        }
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
                    rt.insert(rt.end(), P.paths[k].begin(), P.paths[k].end());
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
    std::vector<double> inv(flows.size(), 0.0);
    std::vector<int64_t> cnt(flows.size(), 0);
    std::vector<double> r;
    for (const auto& d : P.draws) {
        pf_solve(d, cap.data(), r);
        for (size_t i = 0; i < d.act.size(); ++i) {
            inv[d.act[i]] += 1.0 / r[i];
            cnt[d.act[i]] += 1;
        }
    }
    std::vector<std::pair<int, double>> out;
    for (const auto& [b, ks] : by_bank) {
        double s = 0.0;
        for (size_t i = 0; i < ks.size(); ++i) {
            const size_t k = ks[i];
            const double sh = double(flows[k].bytes) * (cnt[k] ? inv[k] / double(cnt[k]) : 1.0 / cap[flows[k].bank]);
            s = i == 0 ? sh : s + sh;
        }
        out.emplace_back(b, std::max(1.0, s / double(std::min<size_t>(K_RESP, ks.size())) / t[b]));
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
        door_kresp_impl(*kresp_prep_ptr(geo, Nt, pcn, w_tb, segs, place, corner), f));
    if (memo.size() >= 8192) {
        memo.clear();
    }
    memo.emplace(key, v);
    return *v;
}

}  // namespace ttnn::experimental::prim::automatmul::cost1d
