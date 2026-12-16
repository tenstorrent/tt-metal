// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// IBW round 11 (DESIGN.md 2.33 / §4 IBW-1 rounds 9-11): the 1D in-place interleaved read as a request-level discrete
// model, the planner's refinement of 1D il candidates (cost1d.cpp il_req_refine). Port of _pyref _mode1d.il_req (same
// arithmetic, same order). Header-only, standard library only (also built by fp_model/ibw/analysis/ilbb.cpp).
//
// Requests (one flit each) on NoC0, X then Y. Per router: input ports X (from x - 1), Y (from y - 1), NIU; per port two
// VC buffers (the request VC and its dateline twin) of `buf` requests, the NIU one queue of NIU_Q. Each cycle an input
// port offers one VC whose head can leave (round robin), each output grants one input (round robin in RTL port order
// NIU, Y, X: the BH crossbar's flit-level round robin, NOC_Specification "VC allocation priorities"; confirmed against
// equal-per-reader merges by the row probe, exabox 270148); a hop takes NOC_HOP cycles (the step) and its downstream
// slot is reserved when the flit leaves; the dateline twin from the link out of a ring's node 0 until the turn. Doors
// (EP_NOC0): a read is accepted while the door holds fewer than `door_rd` reads and held until its response's tail has
// left the door's NIU; the channel streams a read in w_tb / door rate from accept + DOOR_LAT (= IL_RT - 29 NOC_HOP -
// DELIVER: a request and its response cross one x ring and one y ring); responses are (w_tb / 64 + 1)-flit packets on
// the response links (cut-through: a link carries one packet at a time, the head moves a hop per NOC_HOP); the door's
// NIU sends one at a time. Readers: request j of a block issued at start + IL_ISS0 + IL_ISS (j + 1) into the NIU queue
// (stalls while full); the block lands with its last response; the next starts on that and on the coupled loop's gate.
// A class (row, side, launch phase) lands with its readers' last; a class without readers with its (row, side).
//
// Status: out of the default planning path. Since ILCF2 (DESIGN §2.33 round 13) the il price is cost1d's closed form;
// Sim runs only under 1D_ILCF=0 with 1D_ILR on (cost1d il_req_refine, estimate_req / req_bound). It is a per-request,
// cycle-stepped simulation (step = HOP cycles), kept for A / B only: planning prices are closed forms (DESIGN §2.38).
// What the default path still takes from this file: HOP and DELIVER (cost1d's door_lat for ILCF2's door-slot bound).
// Units: AICLK cycles; door_gbps in GB/s (a read's channel time w_tb / (door_gbps / f) is fixed in ns).
// Parameters (Params): door_gbps = noc::CH_GBPS; rt = IL_RT 437 (DRM 263451); iss0 / iss = IL_ISS0 108 / IL_ISS 40.5
// (HRV job G); door_rd = noc::DOOR_RD 8 (NTP 266622); buf = IL_BUF 16; nph = IL_NPH 4 (cost1d.cpp gives their sources).
// The model is DESIGN §4 IBW-1 round 9 ("No fitted constant"); validation: free replays -4.0 .. +3.9 % on il_head.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::il_req {

inline constexpr int GX = 17, GY = 12, NN = GX * GY;  // the NoC torus (17 x 12 routers). Spec: BH NoC geometry
// each bank's NoC0 door (x, y): the pre-relocation DRAM view, = noc::EP_NOC0. Spec: blackhole_140_arch.yaml, DESIGN
// §1.1
inline constexpr int EPX[8] = {0, 0, 0, 0, 9, 9, 9, 9};
inline constexpr int EPY[8] = {11, 2, 9, 5, 11, 3, 8, 6};
// HOP: cycles per router hop (= noc::L_HOP; ttsim's NOC_HOP 9). NIU_Q: the reader NIU's request queue, ttsim's 16 + 4
// (DESIGN §4 IBW-1 round 9). DELIVER: cycles a response takes beyond its hops and its FL flits until it has landed.
// Source (PRV, DESIGN §2.42): fp_model/drm/ilsim/ilsim.cpp lands a response at t + DELIVER + COUNT = 11 + 3,
// ttsim-perf's BH NOC_DELIVER (a head flit at the NIU to its first beat in L1) + NOC_COUNT (to the status counter),
// noc_perf.h. ttsim itself counts a data response done at tail_in + NOC_DELIVER - 2 + NOC_COUNT = head + FL + 11, i.e.
// 11 here.
// Spec-level (ttsim is fitted to the BH RTL, not silicon). It enters the default price through cost1d's
// DOOR_LAT = IL_RT - 29 HOP - DELIVER (162) in ILCF2's door-slot bound, a derivation that does not hold: IL_RT's
// probe reader (DRM 263451, (1, 2) -> door (0, 2)) crossed 17 hops, not 29, and the RISC issue / barrier cycles and
// the response's FL flits are not taken out. DOOR_LAT's own bound is DESIGN §2.42 (PRV-4).
inline constexpr int HOP = 9, NIU_Q = 20, DELIVER = 14;

struct Params {
    double door_gbps = 63.3;  // noc::CH_GBPS
    double rt = 437.0;        // IL_RT
    double iss0 = 108.0, iss = 40.5;
    int door_rd = 8, buf = 16, nph = 4;
};

struct Ring {
    int a[32];
    int h = 0, n = 0;
    bool empty() const { return n == 0; }
    int size() const { return n; }
    int front() const { return a[h]; }
    void push_back(int v) { a[(h + n) & 31] = v; ++n; }
    void pop_front() { h = (h + 1) & 31; --n; }
};
struct Buf {
    Ring q;
    int cap = 16, resv = 0;
    int room() const { return cap - q.size() - resv; }
};

class Sim {
public:
    // readers: (phys x, phys y, n0, ncols); keys / ph: _il_groups' classes (row, side) x nph, consecutive
    Sim(const std::vector<std::array<int64_t, 4>>& readers, const std::vector<std::pair<int64_t, int64_t>>& keys,
        const std::vector<double>& ph, int64_t Kt, int64_t Nt, int64_t ibw, int64_t w_tb, double f, const Params& prm) :
        P_(prm), Nt_(Nt), ibw_(ibw), nb_(Kt / ibw), NR_(int(readers.size())), G_(int(keys.size())),
        NPH_(prm.nph) {
        std::map<std::pair<int64_t, int64_t>, int> base, cnt;
        for (int i = 0; i < G_; ++i) {
            if (!base.count(keys[i])) {
                base[keys[i]] = i;
            }
        }
        members_.assign(G_, {});
        rowside_.assign(G_, {});
        for (int i = 0; i < NR_; ++i) {
            const int px = int(readers[i][0]), py = int(readers[i][1]);
            const std::pair<int64_t, int64_t> k{py, px > 9 ? 1 : 0};
            const int p = cnt[k] % NPH_;
            cnt[k]++;
            const int g = base.at(k) + p;
            rg_.push_back(g);
            rx_.push_back(px);
            ry_.push_back(py);
            rn0_.push_back(int(readers[i][2]));
            rnc_.push_back(int(readers[i][3]));
            nper_.push_back(int(ibw * readers[i][3]));
            t_next_.push_back(ph[g]);
            members_[g].push_back(i);
            rowside_[g - (g % NPH_)].push_back(i);
        }
        B_.resize(NN);
        rr_vc_.assign(NN, {0, 0, 0});
        rr_out_.assign(NN, {0, 0, 0});
        for (auto& n : B_) {
            for (int p = 0; p < 2; ++p) {
                for (int v = 0; v < 2; ++v) {
                    n[p][v].cap = P_.buf;
                }
            }
            n[2][0].cap = NIU_Q;
            n[2][1].cap = 0;
        }
        link_free_.assign(NN * 2, 0.0);
        dq_.resize(8);
        inact_.assign(NN, 0);
        for (int b = 0; b < 8; ++b) {
            door_node_[b] = EPY[b] * GX + EPX[b];
        }
        FL_ = int(w_tb / 64 + 1);
        door_cyc_ = double(w_tb) / (P_.door_gbps / f);
        DOOR_LAT_ = P_.rt - 29.0 * HOP - DELIVER;
        rpath_.resize(size_t(8) * NR_);
        for (int b = 0; b < 8; ++b) {
            for (int i = 0; i < NR_; ++i) {
                std::vector<int>& pth = rpath_[size_t(b) * NR_ + i];
                int x = EPX[b], y = EPY[b];
                while (x != rx_[i]) {
                    pth.push_back((y * GX + x) * 2);
                    x = (x + 1) % GX;
                }
                while (y != ry_[i]) {
                    pth.push_back((y * GX + x) * 2 + 1);
                    y = (y + 1) % GY;
                }
            }
        }
        blk_.assign(NR_, 0);
        jj_.assign(NR_, 0);
        landed_.assign(NR_, 0);
        need_.assign(NR_, 0);
        in_blk_.assign(NR_, 0);
        waitg_.assign(NR_, 0);
        rland_.assign(NR_, std::vector<double>(nb_, NAN));
        land.assign(G_, std::vector<double>(nb_, NAN));
        gate_c_.resize(G_);
        miss_gen_.assign(G_, -1);
        miss_k_.assign(G_, -1);
        link_rem_.assign(NN * 2, 0);
        for (int i = 0; i < NR_; ++i) {
            for (int64_t k = 0; k < nb_; ++k) {
                for (int j = 0; j < nper_[i]; ++j) {
                    const int b = bank_of(i, int(k), j);
                    unacc_[b]++;
                    for (int l : rpath_[size_t(b) * NR_ + i]) {
                        link_rem_[l]++;
                    }
                }
            }
        }
    }

    // the coupled loop's gate: (class, block) -> earliest start (nullopt: not known yet)
    std::function<std::optional<double>(int, int)> gate_fn;
    // called at block landings with the current time (cycles); true: abandon the run
    std::function<bool(double)> abort_fn;
    std::vector<std::vector<double>> land;  // [class][block] cycles (NAN until known)
    bool aborted = false;

    // a hard lower bound (cycles) on the last response's arrival: no read leaves its channel faster than one per channel
    // read time, no response packet crosses a link faster than FL cycles
    double read_bound(double t) const {
        double lb = t;
        for (int b = 0; b < 8; ++b) {
            if (unacc_[b] > 0) {
                lb = std::max(lb, std::max(t, ch_free_[b]) + double(unacc_[b]) * door_cyc_);
            }
        }
        for (int l = 0; l < NN * 2; ++l) {
            if (link_rem_[l] > 0) {
                lb = std::max(lb, std::max(t, link_free_[l]) + double(link_rem_[l]) * FL_);
            }
        }
        return lb;
    }
    int64_t issued() const { return int64_t(qb_.size()); }

    bool run() {
        int left = NR_;
        int64_t step = 0;
        std::vector<std::pair<int, int>> newland;
        while (left > 0) {
            const double t = double(step) * HOP, t1 = t + HOP;
            for (auto& a : arr_) {
                Buf& b = B_[a.n][a.p][a.v];
                b.resv--;
                b.q.push_back(a.id);
                touch(a.n);
            }
            arr_.clear();
            newland.clear();
            auto land_one = [&](int id, double tl) {
                const int i = qr_[id];
                landed_[i]++;
                if (landed_[i] == need_[i]) {
                    const int k = qk_[id];
                    rland_[i][k] = std::ceil(tl);
                    newland.push_back({i, k});
                }
            };
            if (step < int64_t(evb_.size()) && !evb_[step].empty()) {
                std::vector<Ev>& cur = cur_;  // ILFAST: the bucket's buffer and the scratch swap (no allocation)
                cur.clear();
                cur.swap(evb_[step]);
                std::sort(cur.begin(), cur.end());
                for (const Ev& e : cur) {
                    const double te = e.t;
                    const int id = e.id, h = e.h, b = qb_[id], i = qr_[id];
                    const std::vector<int>& pth = rpath_[size_t(b) * NR_ + i];
                    if (h == int(pth.size())) {
                        land_one(id, te + FL_ + DELIVER);
                        continue;
                    }
                    const int l = pth[h];
                    double st = te > link_free_[l] ? te : link_free_[l];
                    if (h == 0 && niu_free_[b] > st) {
                        st = niu_free_[b];
                    }
                    link_free_[l] = st + FL_;
                    link_rem_[l]--;
                    if (h == 0) {
                        niu_free_[b] = st + FL_;
                        dq_[b].push_back({st + FL_, id});
                    }
                    ev_push(st + HOP, id, h + 1);
                }
            }
            for (int b = 0; b < 8; ++b) {
                while (!dq_[b].empty() && dq_[b].front().first < t1) {
                    dq_[b].pop_front();
                    dslots_[b]--;
                    touch(door_node_[b]);
                }
            }
            for (auto& nl : newland) {
                const int i = nl.first, k = nl.second;
                in_blk_[i] = 0;
                blk_[i] = k + 1;
                landed_[i] = 0;
                if (blk_[i] >= nb_) {
                    left--;
                } else {
                    t_next_[i] = rland_[i][k];
                    waitg_[i] = 1;
                }
                const int g = rg_[i];
                std::vector<int> gs{g};
                for (int p = 0; p < NPH_; ++p) {
                    const int gg = g - (g % NPH_) + p;
                    if (members_[gg].empty()) {
                        gs.push_back(gg);
                    }
                }
                for (int gg : gs) {
                    if (std::isnan(land[gg][k])) {
                        const auto v = group_land(gg, k);
                        if (v) {
                            land[gg][k] = *v;
                        }
                    }
                }
            }
            if (!newland.empty()) {
                ++land_gen_;  // the coupled loop's inputs changed: a gate not known before may be known now
            }
            if (!newland.empty() && abort_fn && abort_fn(t)) {
                aborted = true;
                return false;
            }
            for (int i = 0; i < NR_; ++i) {
                if (blk_[i] >= nb_) {
                    continue;
                }
                if (!in_blk_[i]) {
                    if (waitg_[i] || blk_[i] == 0) {
                        const auto c = gate(i, blk_[i]);
                        if (!c) {
                            continue;
                        }
                        if (*c > t_next_[i]) {
                            t_next_[i] = *c;
                        }
                        waitg_[i] = 0;
                    }
                    if (t_next_[i] >= t1) {
                        continue;
                    }
                    in_blk_[i] = 1;
                    jj_[i] = 0;
                    landed_[i] = 0;
                    need_[i] = nper_[i];
                    t_next_[i] = std::max(t_next_[i], t) + P_.iss0 + P_.iss;
                }
                const int n = ry_[i] * GX + rx_[i];
                Buf& nbuf = B_[n][2][0];
                while (jj_[i] < nper_[i] && t_next_[i] < t1 && nbuf.room() > 0) {
                    const int b = bank_of(i, blk_[i], jj_[i]);
                    jj_[i]++;
                    qb_.push_back(b);
                    qr_.push_back(i);
                    qk_.push_back(blk_[i]);
                    qx_.push_back(rx_[i]);
                    qy_.push_back(ry_[i]);
                    qd_.push_back(2);
                    ql_.push_back(0);
                    nbuf.q.push_back(int(qb_.size()) - 1);
                    touch(n);
                    t_next_[i] += P_.iss;
                }
                if (jj_[i] >= nper_[i]) {
                    t_next_[i] = 1e30;
                }
            }
            route(t);
            ++step;
            if (step > 40000000LL) {
                return false;
            }
        }
        for (int g = 0; g < G_; ++g) {
            for (int64_t k = 0; k < nb_; ++k) {
                if (std::isnan(land[g][k])) {
                    const auto v = group_land(g, int(k));
                    land[g][k] = v ? *v : 0.0;
                }
            }
        }
        return true;
    }

private:
    struct Ev {
        double t;
        int64_t seq;
        int id, h;
        bool operator<(const Ev& o) const { return t < o.t || (t == o.t && seq < o.seq); }
    };
    struct Arr {
        int n, p, v, id;
    };
    Params P_;
    int64_t Nt_, ibw_, nb_;
    int NR_, G_, NPH_;
    std::vector<int> rx_, ry_, rn0_, rnc_, nper_, rg_;
    std::vector<std::vector<int>> members_, rowside_;
    std::vector<std::array<std::array<Buf, 2>, 3>> B_;
    std::vector<std::array<int, 3>> rr_vc_, rr_out_;
    std::vector<int> qb_, qr_, qk_, qx_, qy_, qd_, ql_;
    int dslots_[8] = {0};
    double ch_free_[8] = {0}, niu_free_[8] = {0};
    std::vector<double> link_free_;
    std::vector<std::deque<std::pair<double, int>>> dq_;
    std::vector<std::vector<Ev>> evb_;
    int64_t evn_ = 0;
    std::vector<std::vector<int>> rpath_;
    std::vector<int> blk_, jj_, landed_, need_;
    std::vector<char> in_blk_, waitg_;
    std::vector<double> t_next_;
    std::vector<std::vector<double>> rland_;
    std::vector<std::map<int, double>> gate_c_;
    std::vector<Ev> cur_;
    std::vector<int> act2_;
    std::vector<int64_t> miss_gen_;
    std::vector<int> miss_k_;
    int64_t land_gen_ = 0;
    std::vector<int> active_;
    std::vector<char> inact_;
    std::vector<Arr> arr_;
    int door_node_[8];
    int FL_;
    double door_cyc_, DOOR_LAT_;
    int64_t unacc_[8] = {0};
    std::vector<int64_t> link_rem_;

    int bank_of(int i, int b, int j) const {
        const int h = j / rnc_[i], w = j % rnc_[i];
        return int(((int64_t(b) * ibw_ + h) * Nt_ + rn0_[i] + w) % 8);
    }
    void touch(int n) {
        if (!inact_[n]) {
            inact_[n] = 1;
            active_.push_back(n);
        }
    }
    void ev_push(double te, int id, int h) {
        int64_t s = int64_t(std::floor(te / HOP));
        if (s < 0) {
            s = 0;
        }
        if (int64_t(evb_.size()) <= s) {
            evb_.resize(size_t(s) + 4096);
        }
        evb_[s].push_back(Ev{te, ++evn_, id, h});
    }
    std::optional<double> group_land(int g, int k) const {
        const std::vector<int>& mem = members_[g].empty() ? rowside_[g - (g % NPH_)] : members_[g];
        double v = -1.0;
        for (int i : mem) {
            const double x = rland_[i][k];
            if (std::isnan(x)) {
                return std::nullopt;
            }
            v = x > v ? x : v;
        }
        return v;
    }
    // ILFAST: gate_fn is a function of the landings alone (the coupled loop advances on them; with them unchanged a
    // second call makes no progress and returns the same), so a gate not known is not asked again until a block lands
    std::optional<double> gate(int i, int k) {
        const int g = rg_[i];
        const auto it = gate_c_[g].find(k);
        if (it != gate_c_[g].end()) {
            return it->second;
        }
        if (miss_gen_[g] == land_gen_ && miss_k_[g] == k) {
            return std::nullopt;
        }
        const std::optional<double> c = gate_fn ? gate_fn(g, k) : std::optional<double>(0.0);
        if (c) {
            gate_c_[g][k] = *c;
        } else {
            miss_gen_[g] = land_gen_;
            miss_k_[g] = k;
        }
        return c;
    }
    void route(double t) {
        std::vector<int>& act2 = act2_;  // ILFAST: double-buffered active list (no allocation)
        act2.clear();
        act2.swap(active_);
        for (int n : act2) {
            inact_[n] = 0;
        }
        for (int n : act2) {
            auto& Bn = B_[n];
            const int x = n % GX, y = n / GX;
            int sent[3] = {0, 0, 0};
            bool movedany = false;
            for (int cyc = 0; cyc < HOP; ++cyc) {
                int offer_vc[3] = {-1, -1, -1}, offer_out[3] = {-1, -1, -1};
                for (int p = 0; p < 3; ++p) {
                    const int nv = p == 2 ? 1 : 2;
                    for (int k = 1; k <= nv; ++k) {
                        const int v = (rr_vc_[n][p] + k) % nv;
                        Buf& bb = Bn[p][v];
                        if (bb.q.empty()) {
                            continue;
                        }
                        const int rid = bb.q.front(), b = qb_[rid];
                        const int o = x != EPX[b] ? 0 : (y != EPY[b] ? 1 : 2);
                        if (sent[o] >= HOP) {
                            continue;
                        }
                        if (o == 2) {
                            if (dslots_[b] >= P_.door_rd) {
                                continue;
                            }
                        } else {
                            const int dline = o == 0 ? (x == 0) : (y == 0);
                            const int d = ((o == qd_[rid]) ? ql_[rid] : 0) | dline;
                            const int nn = o == 0 ? y * GX + (x + 1) % GX : ((y + 1) % GY) * GX + x;
                            if (B_[nn][o][d].room() <= 0) {
                                continue;
                            }
                        }
                        offer_vc[p] = v;
                        offer_out[p] = o;
                        break;
                    }
                }
                bool moved = false;
                for (int o = 0; o < 3; ++o) {
                    static constexpr int ord[3] = {2, 1, 0};
                    for (int k = 1; k <= 3; ++k) {
                        const int p = ord[(rr_out_[n][o] + k) % 3];
                        if (offer_out[p] != o) {
                            continue;
                        }
                        Buf& bb = Bn[p][offer_vc[p]];
                        const int rid = bb.q.front();
                        bb.q.pop_front();
                        if (p == 0) {
                            touch(y * GX + (x - 1 + GX) % GX);
                        } else if (p == 1) {
                            touch(((y - 1 + GY) % GY) * GX + x);
                        }
                        rr_vc_[n][p] = offer_vc[p];
                        rr_out_[n][o] = (rr_out_[n][o] + k) % 3;
                        sent[o]++;
                        moved = true;
                        if (o == 2) {
                            const int b = qb_[rid];
                            dslots_[b]++;
                            unacc_[b]--;
                            const double cr = std::max(t + cyc + DOOR_LAT_, ch_free_[b]);
                            ch_free_[b] = cr + door_cyc_;
                            ev_push(cr, rid, 0);
                        } else {
                            const int dline = o == 0 ? (x == 0) : (y == 0);
                            const int d = ((o == qd_[rid]) ? ql_[rid] : 0) | dline;
                            qd_[rid] = o;
                            ql_[rid] = d;
                            if (o == 0) {
                                qx_[rid] = (x + 1) % GX;
                            } else {
                                qy_[rid] = (y + 1) % GY;
                            }
                            const int nn = qy_[rid] * GX + qx_[rid];
                            B_[nn][o][d].resv++;
                            arr_.push_back({nn, o, d, rid});
                        }
                        break;
                    }
                }
                if (!moved) {
                    break;
                }
                movedany = true;
            }
            if (movedany && (!Bn[0][0].q.empty() || !Bn[0][1].q.empty() || !Bn[1][0].q.empty() ||
                             !Bn[1][1].q.empty() || !Bn[2][0].q.empty())) {
                touch(n);
            }
        }
    }
};

// ILFAST: the layout's read load (reads per bank, the busiest response link's packets), for whole_run_bound at any clock
struct Load {
    std::array<double, 8> bank{};
    double link = 0.0;
};
inline Load layout_load(const std::vector<std::array<int64_t, 4>>& readers, int64_t Kt, int64_t Nt) {
    Load L;
    std::vector<double> lk(size_t(NN) * 2, 0.0);
    for (const auto& r : readers) {
        std::array<int64_t, 8> cnt{};
        for (int64_t k = 0; k < Kt; ++k) {
            for (int64_t w = 0; w < r[3]; ++w) {
                cnt[(k * Nt + r[2] + w) % 8]++;
            }
        }
        for (int b = 0; b < 8; ++b) {
            if (!cnt[b]) {
                continue;
            }
            L.bank[b] += double(cnt[b]);
            int x = EPX[b], y = EPY[b];
            while (x != r[0]) {
                lk[size_t((y * GX + x) * 2)] += double(cnt[b]);
                x = (x + 1) % GX;
            }
            while (y != r[1]) {
                lk[size_t((y * GX + x) * 2 + 1)] += double(cnt[b]);
                y = (y + 1) % GY;
            }
        }
    }
    L.link = *std::max_element(lk.begin(), lk.end());
    return L;
}
// = whole_run_bound (and Sim::read_bound(0)): the same values, the same operations
inline double load_bound(const Load& L, int64_t w_tb, double f, double door_gbps) {
    const double door_cyc = double(w_tb) / (door_gbps / f);
    const int FL = int(w_tb / 64 + 1);
    double rb = L.link * FL;
    for (int b = 0; b < 8; ++b) {
        rb = std::max(rb, L.bank[b] * door_cyc);
    }
    return rb;
}

// the read's whole-run capacity bound (cycles) at clock f from the layout alone: the busiest door's reads x its channel
// read time and the busiest response link's packets x FL (each a hard bound on the last response's arrival)
inline double whole_run_bound(const std::vector<std::array<int64_t, 4>>& readers, int64_t Kt, int64_t Nt, int64_t w_tb,
                              double f, double door_gbps) {
    std::array<double, 8> nbk{};
    std::vector<double> lk(size_t(NN) * 2, 0.0);
    for (const auto& r : readers) {
        std::array<int64_t, 8> cnt{};
        for (int64_t k = 0; k < Kt; ++k) {
            for (int64_t w = 0; w < r[3]; ++w) {
                cnt[(k * Nt + r[2] + w) % 8]++;
            }
        }
        for (int b = 0; b < 8; ++b) {
            if (!cnt[b]) {
                continue;
            }
            nbk[b] += double(cnt[b]);
            int x = EPX[b], y = EPY[b];
            while (x != r[0]) {
                lk[size_t((y * GX + x) * 2)] += double(cnt[b]);
                x = (x + 1) % GX;
            }
            while (y != r[1]) {
                lk[size_t((y * GX + x) * 2 + 1)] += double(cnt[b]);
                y = (y + 1) % GY;
            }
        }
    }
    const double door_cyc = double(w_tb) / (door_gbps / f);
    const int FL = int(w_tb / 64 + 1);
    double rb = *std::max_element(lk.begin(), lk.end()) * FL;
    for (int b = 0; b < 8; ++b) {
        rb = std::max(rb, nbk[b] * door_cyc);
    }
    return rb;
}

}  // namespace ttnn::experimental::prim::automatmul::il_req
