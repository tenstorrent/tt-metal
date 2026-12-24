// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _ccl.py's planning and pricing (see ccl_model.hpp). Float expressions keep the Python operation order
// (parity (a) is bit-exact on Linux: parity/run_ccl_parity.sh).

#include "ccl_model.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "../amm_hw.hpp"
#include "../amm_debug.hpp"
#include "../amm_lock_scheme.hpp"  // FabricScope
#include "../model/plan_bands.hpp"  // py_round
#include "../model/clock.hpp"
#include "../model/plan_pool.hpp"  // PLAN2

namespace ttnn::experimental::prim::automatmul::ccl {

namespace {
int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
int64_t floordiv(int64_t a, int64_t b) {  // Python //
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}
double pmax(double a, double b) { return b > a ? b : a; }  // Python max(a, b): the first unless b is larger
}  // namespace

std::vector<uint32_t> ring_order(uint32_t r) { return {r, (r + N - 1) % N, (r + 1) % N, (r + 2) % N}; }

// ------------------------------------------------------------------------------------------------ GCL: group topology
bool gen(const RingGeo& g) { return !(g.ring && g.n == N); }
bool ring4(const RingGeo& g) { return g.ring && g.n == N; }
bool gen_of(const RingGeo& g, bool mc) { return gen(g) || (mc && ring4(g)); }

std::optional<uint32_t> nbr(const RingGeo& g, uint32_t r, uint32_t d) {
    if (g.ring) {
        return d == 0 ? (r + 1) % g.n : (r + g.n - 1) % g.n;
    }
    if (d == 0) {
        return r + 1 < g.n ? std::optional<uint32_t>(r + 1) : std::nullopt;
    }
    return r > 0 ? std::optional<uint32_t>(r - 1) : std::nullopt;
}

std::vector<BlockSrc> block_table(const RingGeo& g, uint32_t r) {
    std::vector<BlockSrc> out;
    const uint32_t n = g.n;
    if (g.ring) {
        if (n < 4 || n % 2) {
            throw std::invalid_argument("automatmul CCL: a ring of " + std::to_string(n) +
                                        " dies (the gather needs an even ring of >= 4 dies)");
        }
        for (uint32_t k = 0; k + 1 < n / 2; ++k) {
            out.push_back({1u, k});
            out.push_back({2u, k});
        }
        out.push_back({3u, n / 2 - 1});
        return out;
    }
    for (uint32_t k = 0; k + 1 < n; ++k) {
        if (k < r) {
            out.push_back({1u, k});
        }
        if (k + 1 + r < n) {
            out.push_back({2u, k});
        }
    }
    return out;
}

std::vector<uint32_t> ring_order(const RingGeo& g, uint32_t r) {
    std::vector<uint32_t> out{r};
    for (const auto& b : block_table(g, r)) {
        const uint32_t d = b.dirs == 2 ? 1 : 0;  // both (the ring's last block): r + n / 2 either way
        out.push_back(d == 0 ? (r + g.n - 1 - b.seg) % g.n : (r + 1 + b.seg) % g.n);
    }
    return out;
}

namespace {
uint32_t block_of(const RingGeo& g, uint32_t r, uint32_t d, uint32_t seg) {
    const auto t = block_table(g, r);
    for (uint32_t b = 0; b < t.size(); ++b) {
        if ((t[b].dirs >> d) & 1u && t[b].seg == seg) {
            return b + 1;
        }
    }
    throw std::logic_error("automatmul CCL: rank " + std::to_string(r) + " has no block of direction " +
                           std::to_string(d) + " segment " + std::to_string(seg));
}
}  // namespace

WorkerSeg worker_seg(const RingGeo& g, uint32_t r, uint32_t d) {
    WorkerSeg w;
    const uint32_t n = g.n;
    if (g.ring) {
        w.nss = w.nsr = n / 2;
        w.half = true;
    } else {
        // the forward chain carries ranks 0..r into r + 1, the backward chain ranks r..n-1 into r - 1
        w.nss = nbr(g, r, d) ? (d == 0 ? r + 1 : n - r) : 0;
        w.nsr = d == 0 ? r : n - 1 - r;
    }
    const auto o = nbr(g, r, d);
    for (uint32_t s = 0; s < w.nss; ++s) {
        w.dst.push_back(block_of(g, *o, d, s));
        w.src.push_back(s == 0 ? 0xffu : block_of(g, r, d, s - 1));
    }
    return w;
}

McWorker mc_worker(const RingGeo& g, uint32_t r, uint32_t d) {
    McWorker m;
    const uint32_t n = g.n;
    if (g.ring) {
        const uint32_t h = n / 2;
        m.ra = d == 0 ? h : h - 1;
        m.rb = d == 0 ? h - 1 : h;
        m.rr = h;
        m.farhalf = true;
        for (uint32_t k = 1; k <= h; ++k) {
            m.src.push_back(d == 0 ? (r + n - k) % n : (r + k) % n);
        }
        return m;
    }
    m.ra = m.rb = m.rr = d == 0 ? n - 1 - r : r;
    const uint32_t ns = d == 0 ? r : n - 1 - r;
    for (uint32_t k = 1; k <= ns; ++k) {
        m.src.push_back(d == 0 ? r - k : r + k);
    }
    return m;
}

// GCL: off by default (debug hook CCL_MC=1): measured on the Galaxy (d01u08, gcl/res/bench_ag) the multicast gather
// made FusedAG 7-18 % slower than the store-and-forward one on every compute-bound Qwen TP8 shape (gdn_in / attn qkv
// 1024-4096, MLP gate|up 512-4096) and faster only where the gather binds (gdn_out 4096: 811 vs 925 us); its packets
// also arrive far later than the wire-rate price (gdn_out 1024: priced 130, measured 200 us). Mechanism open (§4 GCL-1).
// GCL7 (DESIGN.md 2.83): the multicast gather is offered on a general group's line (no ring: see the note above, not
// re-measured), for 2- / 4-tile packets; CCL_MC=0 / 1 (A / B) restrict / force it
GatherKinds gather_kinds(const RingGeo& g, uint32_t tb) {
    GatherKinds k;
    // (an fp32 x: 1-tile packets, store-and-forward; GCL9: a 2D torus ring stays store-and-forward even when forced, its
    // two ranges per worker would need two 2D maps per packet: xag_common.h asserts one range under XAG_F2D)
    // GCL13 (DESIGN.md 2.109): the 4-die ring's multicast gather is the general one with n = 4 (gen_of), and only on a
    // fabric with bubble flow control (a range-2 multicast is forwarded by the routers around the ring: without it the
    // forwarding channels of the four routers can wait on each other, a deadlock, under FABRIC_1D)
    const bool can = (gen(g) || (ring4(g) && g.bfc)) && 2 * tb <= FAB_PAYLOAD_B && !(g.f2d && g.ring);
    const auto h = debug::get_or("CCL_MC", "");
    if (h == "0" || !can) {
        return k;
    }
    if (h == "1") {
        return GatherKinds{false, true};
    }
    k.mc = !g.ring;  // a line by price (GCL7); a ring store-and-forward (GCL-1; GCL13: the 4-die ring under CCL_MC=1)
    return k;
}

double mc_link_us(uint32_t payload_bytes, double f_ghz, uint32_t hdr_b) {
    // GCL7 (DESIGN.md 2.83): the slower of the hop's forwarding and the link's bytes, AICLK cycles at f [H]. GCL9
    // (DESIGN.md 2.89): under a 2D fabric (hdr_b > 0) the hop forwards at FAB_FWD_CYC_2D; the link law is the same
    // (measured under 2D within 1.5 %)
    return pmax(hdr_b > 0 ? FAB_FWD_CYC_2D : FAB_FWD_CYC, FAB_LINK_C0 + FAB_LINK_CPB * double(payload_bytes)) /
           (f_ghz * 1e3);
}

std::pair<uint32_t, uint32_t> mm_grid(const RingGeo* g) {
    return g == nullptr ? GRID : std::pair<uint32_t, uint32_t>{g->fx, g->fy - 1};
}

uint32_t default_kbw(uint32_t Ktl, uint32_t cap) {
    uint32_t best = 0;
    for (uint32_t d = 2; d <= std::min(Ktl, cap); ++d) {
        if (Ktl % d == 0 && d % 2 == 0) {
            best = std::max(best, d);
        }
    }
    if (best == 0) {
        throw std::invalid_argument("automatmul CCL: no even K block divides the slice");
    }
    return best;
}

std::vector<uint32_t> divisors(uint32_t n, uint32_t cap) {
    std::vector<uint32_t> out;
    for (uint32_t d = 1; d <= std::min(n, cap); ++d) {
        if (n % d == 0) {
            out.push_back(d);
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ worker cores
std::vector<Core> free_cores(std::pair<uint32_t, uint32_t> used, std::pair<uint32_t, uint32_t> full, uint32_t n) {
    const int64_t gx = used.first, gy = used.second, fx = full.first, fy = full.second;
    std::vector<Core> out;
    for (int64_t y = fy - 1; y > gy - 1; --y) {
        for (int64_t x = 0; x < fx; ++x) {
            out.emplace_back(x, y);
        }
    }
    for (int64_t x = fx - 1; x > gx - 1; --x) {
        for (int64_t y = 0; y < gy; ++y) {
            out.emplace_back(x, y);
        }
    }
    if (out.size() < n) {
        throw std::invalid_argument("automatmul CCL: the plan's grid leaves too few free cores for the workers");
    }
    out.resize(n);
    return out;
}

std::optional<std::vector<Core>> distinct_row_cores(
    std::pair<uint32_t, uint32_t> used, std::pair<uint32_t, uint32_t> full, uint32_t n) {
    const int64_t gx = used.first, gy = used.second, fx = full.first, fy = full.second;
    std::map<int64_t, int64_t> by_row;
    for (int64_t y = fy - 1; y >= 0; --y) {
        for (int64_t x = fx - 1; x >= 0; --x) {
            if (x >= gx || y >= gy) {
                by_row[y] = x;  // the first (eastmost) free cell of the row
                break;
            }
        }
    }
    if (by_row.size() < n) {
        return std::nullopt;
    }
    std::vector<Core> out;
    for (auto it = by_row.rbegin(); it != by_row.rend() && out.size() < n; ++it) {
        out.emplace_back(it->second, it->first);
    }
    return out;
}

std::set<noc::Link> rx_door_links(const RingGeo& g, uint32_t r) {
    std::set<noc::Link> out;
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < g.L; ++l) {
            if (!g.eth.count({r, d, l})) {
                continue;  // GCL: a line's end
            }
            const auto src = noc::eth_core(g.eth.at({r, d, l}));
            for (const auto& door : noc::EP_NOC1) {
                const auto rt = noc::route(1, src, door);
                for (size_t i = 1; i + 1 < rt.size(); ++i) {
                    if (rt[i].kind == noc::Link::Hop && rt[i].noc == 1) {
                        out.insert(rt[i]);
                    }
                }
            }
        }
    }
    return out;
}

Placement choose_workers(
    const RingGeo& g, const cost::Geometry& geo, std::pair<uint32_t, uint32_t> used, uint32_t L, const LoopCosts& lc,
    const std::vector<std::pair<std::string, int>>& exclude, double loop_us, double f_ghz) {
    const std::pair<uint32_t, uint32_t> full{g.fx, g.fy};
    std::vector<std::pair<std::string, std::vector<Core>>> cands{{"row", free_cores(used, full, 2 * L)}};
    if (auto dr = distinct_row_cores(used, full, 2 * L)) {
        cands.emplace_back("rows", *dr);
    }
    Placement out;
    for (const auto& [name, cores] : cands) {
        std::vector<noc::XY> phys;
        for (const auto& c : cores) {
            phys.push_back(geo.phys.at(c));
        }
        for (int nc = 0; nc < 2; ++nc) {
            double worst = 0.0;
            bool shared = false;
            for (uint32_t r = 0; r < g.n * g.groups; ++r) {
                std::vector<noc::EthStream> streams;
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        if (g.eth.count({r, d, l})) {  // GCL: a line's end has no stream that way
                            streams.push_back({phys[d * L + l], g.eth.at({r, d, l}), nc, loop_us});
                        }
                    }
                }
                // GCL6 (DESIGN.md 2.80): NoC1 senders share their links with the incoming payload writes (Ethernet
                // core -> every bank's NoC1 door, the packets of the same rate the die sends, spread over the 8 banks)
                noc::Flows rx;
                if (nc == 1 && lc.rx_wr_flits > 0) {
                    const double cap = double(lc.rx_wr_flits * noc::FLIT) / (loop_us * 1e3 * f_ghz) / 8.0;
                    for (uint32_t d = 0; d < 2; ++d) {
                        for (uint32_t l = 0; l < L; ++l) {
                            if (g.eth.count({r, d, l})) {
                                for (const auto& door : noc::EP_NOC1) {
                                    rx.push_back({noc::route(1, noc::eth_core(g.eth.at({r, d, l})), door), cap});
                                }
                            }
                        }
                    }
                }
                const auto ts = noc::eth_stream_times(streams, rx, f_ghz, 4096, lc.pkt_flits);
                std::set<noc::Link> seen;
                if (nc == 1) {
                    seen = rx_door_links(g, r);
                }
                for (const auto& s : streams) {
                    const auto rt = noc::route(nc, s.worker, noc::eth_core(s.ch));
                    std::set<noc::Link> ls(rt.begin() + 1, rt.end() - 1);
                    for (const auto& k : ls) {
                        if (seen.count(k)) {
                            shared = true;
                            break;
                        }
                    }
                    seen.insert(ls.begin(), ls.end());
                }
                double mt = ts.empty() ? 0.0 : ts[0];
                for (double t : ts) {
                    mt = pmax(mt, t);
                }
                worst = pmax(worst, mt);
            }
            const double t = shared ? pmax(worst, T_PKT_US) : worst;
            const double rd = lc.rd_us + lc.ret_us[1 - nc];
            const double t_pair = pmax(pmax(t, lc.snd_us), rd);
            out.table.push_back(PlaceRow{name, nc, cost::py_round(t, 4), cost::py_round(t_pair, 4),
                                         cost::py_round(worst, 4), shared, cores});
        }
        // GCL14 (DESIGN.md 2.109): mixed sender NoCs (noc 2 + xd: direction xd's senders on NoC0, reader on NoC1 with
        // its 1 KiB split; the other direction's senders on NoC1 beside the incoming payload writes, reader on NoC0).
        // Each direction's packet time from its own streams (max-min over every stream and the payload writes, one
        // die at a time); a direction's shared route (its two streams) at XAG_MIX_S1_CYC / _S0_CYC (below M1's and X3's
        // 3-4 stream caps), the
        // NoC1 reader at XAG_MIX_RD1_CYC where measured (the row form). The even split (J1b: the per-direction times
        // within 3 %, the 72 / 256 split slower: 606-618 against 592-600 us); t_pair = the busier direction. A tie
        // between the two orientations keeps xd 0 (J1b: xd 0 592-600, xd 1 644 us; the model does not separate them,
        // §4 GCL14-1)
        for (int xd = 0; lc.xnoc && xd < 2; ++xd) {
            std::array<double, 2> worst{0.0, 0.0};
            std::array<bool, 2> shd{false, false};
            auto nc_of = [&](uint32_t d) { return int(d) == xd ? 0 : 1; };
            for (uint32_t r = 0; r < g.n * g.groups; ++r) {
                std::vector<noc::EthStream> streams;
                std::vector<uint32_t> sd;
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        if (g.eth.count({r, d, l})) {
                            streams.push_back({phys[d * L + l], g.eth.at({r, d, l}), nc_of(d), loop_us});
                            sd.push_back(d);
                        }
                    }
                }
                noc::Flows rx;
                if (lc.rx_wr_flits > 0) {  // (the NoC1 direction's links carry the incoming payload writes)
                    const double cap = double(lc.rx_wr_flits * noc::FLIT) / (loop_us * 1e3 * f_ghz) / 8.0;
                    for (uint32_t d = 0; d < 2; ++d) {
                        for (uint32_t l = 0; l < L; ++l) {
                            if (g.eth.count({r, d, l})) {
                                for (const auto& door : noc::EP_NOC1) {
                                    rx.push_back({noc::route(1, noc::eth_core(g.eth.at({r, d, l})), door), cap});
                                }
                            }
                        }
                    }
                }
                const auto ts = noc::eth_stream_times(streams, rx, f_ghz, 4096, lc.pkt_flits);
                // a stream's route shared with another stream's or (NoC1) the payload writes'
                const auto rxl = rx_door_links(g, r);
                std::vector<std::set<noc::Link>> ls;
                for (const auto& s : streams) {
                    const auto rt = noc::route(s.noc, s.worker, noc::eth_core(s.ch));
                    ls.emplace_back(rt.begin() + 1, rt.end() - 1);
                }
                for (size_t i = 0; i < streams.size(); ++i) {
                    bool sh = false;
                    for (const auto& k : ls[i]) {
                        sh = sh || (streams[i].noc == 1 && rxl.count(k));
                        for (size_t j = 0; j < streams.size() && !sh; ++j) {
                            sh = j != i && ls[j].count(k);
                        }
                        if (sh) {
                            break;
                        }
                    }
                    shd[sd[i]] = shd[sd[i]] || sh;
                    worst[sd[i]] = pmax(worst[sd[i]], ts[i]);
                }
            }
            std::array<double, 2> a{0.0, 0.0};
            for (uint32_t d = 0; d < 2; ++d) {
                const bool s1 = nc_of(d) == 1;
                const double t =
                    shd[d] ? pmax(worst[d], (s1 ? XAG_MIX_S1_CYC : XAG_MIX_S0_CYC) / (F_LOOP_GHZ * 1e3)) : worst[d];
                const double rd = (!s1 && lc.mix_rd1_us > 0.0) ? lc.mix_rd1_us : lc.rd_us + lc.ret_us[1 - nc_of(d)];
                a[d] = pmax(pmax(t, lc.snd_us), rd);
            }
            const uint32_t fs = 0;  // the even split
            const double t_pair = pmax(a[0], a[1]);
            PlaceRow row{name, 2 + xd, cost::py_round(pmax(worst[0], worst[1]), 4), cost::py_round(t_pair, 4),
                         cost::py_round(pmax(worst[0], worst[1]), 4), shd[0] || shd[1], cores};
            row.fsplit = fs;
            row.td = a;
            out.table.push_back(row);
        }
    }
    // debug hooks XRD_PLACE / XRD_NOC force the placement / sender NoC (then the exclusions do not apply)
    const auto fp = debug::get("XRD_PLACE"), fn = debug::get("XRD_NOC");
    std::vector<const PlaceRow*> ok;
    for (const auto& e : out.table) {
        if ((!fp || e.place == *fp) && (!fn || e.noc == std::stoi(*fn)) &&
            (fp || fn || std::find(exclude.begin(), exclude.end(), std::make_pair(e.place, e.noc)) == exclude.end()) &&
            (fp || fn || !(lc.no_shared && e.shared))) {
            ok.push_back(&e);
        }
    }
    if (ok.empty() && lc.no_shared && !fp && !fn) {  // GCL8: every placement shares routes: the plan is not placeable
        out.cores = out.table.front().cores;
        out.noc = out.table.front().noc;
        out.t_pair = std::numeric_limits<double>::infinity();
        return out;
    }
    if (ok.empty()) {
        for (const auto& e : out.table) {
            ok.push_back(&e);
        }
    }
    const PlaceRow* best = nullptr;
    auto key = [](const PlaceRow* e) { return std::make_tuple(e->t_pair, e->place != "row", e->noc != 1); };
    for (const auto* e : ok) {
        if (best == nullptr || key(e) < key(best)) {
            best = e;
        }
    }
    out.cores = best->cores;
    out.noc = best->noc;
    out.t_pair = best->t_pair;
    out.fsplit = best->fsplit;  // (GCL14: a mixed row's split and per-direction times)
    out.td = best->td;
    return out;
}

// ------------------------------------------------------------------------------------------------ plans
namespace {
thread_local std::optional<uint32_t> t_room;
}
CclRoomScope::CclRoomScope(std::optional<uint32_t> room) : old(t_room) { t_room = room; }
CclRoomScope::~CclRoomScope() { t_room = old; }
uint32_t ccl_cb_budget() {
    if (!t_room) {
        return L1_CB_BUDGET_2D;
    }
    const uint32_t fence = 128;  // FENCE_CB (ccl_program.cpp program_2d)
    return std::min<uint32_t>(L1_CB_BUDGET_2D, *t_room > fence ? *t_room - fence : 0);
}

cost::CostEpi ccl_epi(const std::optional<std::string>& act, Dt idt, Dt odt, bool bias, Dt bdt) {
    cost::CostEpi e;
    e.act = hw::act_variant(hw::act_key(act), odt);
    e.odt = odt;
    e.idt = idt;    // GCL2: the activation's (and the gathered pages') dtype
    e.bias = bias;  // GCL2: a fused bias (2D epilogue)
    e.bdt = bdt;
    e.half32 = false;
    return e;
}

namespace {
// plan_2d's candidate filter for one Plan2DArgs (nullopt: the args admit no plan, e.g. tr_only where tr is refused)
std::optional<cost2d::CandKw> plan_kw(const WeightLayout& w, const cost::CostEpi& epi, const Plan2DArgs& a) {
    cost2d::CandKw kw;
    const double osc = hw::out_scale(epi.act, epi.odt);  // AutoMatmulWeight.epi_kw
    if (hw::is_pair(epi.act) || osc != 1.0) {
        kw.pair = hw::is_pair(epi.act);
        kw.oscale = osc;
        kw.ocb = uint32_t(2048 * osc);
    }
    if (a.ocb) {
        kw.ocb = *a.ocb;
    }
    kw.rem = a.rem;
    kw.amm_only = true;
    kw.one_chunk = a.one_chunk;  // GCL3
    // GCL6: transposed candidates (FusedAG), not for a pair activation (SwiGLU), output chunks or an L1 weight read in
    // place: none has a device check on a transposed collective program yet (GCL4, 2026-12-18). GCL5-FB (2026-12-19):
    // the fused addcmul is offered transposed (amm_tern.h reads its block from runtime args; mm2d's add_tern uses the
    // logical block, so the orientation moves only the cores; the audit: doors OK, RVL SAFE, K18 OK, fabric off / on)
    kw.tr = a.tr && !hw::is_pair(epi.act) && !epi.ochunk && !w.l1_banks;  // (GCL5-FB: the addcmul too)
    if (a.tr_only && !kw.tr) {
        return std::nullopt;
    }
    kw.tr_only = a.tr_only;
    kw.ochunk = epi.ochunk;      // GCL4 (C8): output chunks (the fused AG's chunk writes)
    // GCL2 (DESIGN.md 2.52): the call's activation dtype, fused bias, Dst format and an in-place weight, as
    // Planner::plan2d_kw sets them; for a prepared bf16 call every value is the CandKw default (prices unchanged)
    kw.atb = hw::dt_tile_bytes(epi.idt, 32);
    kw.bias = epi.bias && (!hw::is_pair(epi.act) || debug::get_or("SWIGLU_BIAS", "") != "0");  // GCL4 F22b
    kw.bias_tb = hw::dt_tile_bytes(epi.bdt, 32);
    if (epi.tern) {  // GCL5 (C9): the fused addcmul in the 2D program (FusedAG)
        kw.tern = epi.tern;
        kw.ta_tb = hw::dt_tile_bytes(epi.tadt, 32);
        kw.tbb = hw::dt_tile_bytes(epi.tbdt, 32);
        kw.tern_s1 = epi.tern_s1;
    }
    kw.dst16 = !hw::dst_fp32(w.dst_fp32, epi.fp32_out());
    kw.il = w.il;
    kw.trb = w.trb;
    kw.mmb = w.ttr && w.tr_tiles();
    kw.l1b = w.l1_banks;
    if (w.l1_banks) {
        kw.phys_x = &w.phys_x;
        kw.gx = w.gx;
        kw.l1shr = w.l1_shr;
        kw.l1shc = w.l1_shc;
    }
    return kw;
}
}  // namespace

std::vector<std::optional<Plan2D>> plan_2d_multi(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t S, const std::vector<Plan2DArgs>& as,
    const std::function<void()>& alongside) {
    // GCL8 (DESIGN.md 2.80, planning time): every (args, ibw) search is one cost2d::plan call, independent of the others
    // (the planner's memos are thread-local caches; the caller's thread-local inputs, the clock model, the CCL room and
    // the fabric bit, are carried to every worker), so they run on up to min(16, cores) threads; each args' plan is then
    // chosen over its ibws in their order, as the sequential loop did: the same plans, bit for bit
    const std::string dt = cost::dtype_name(w), fid = cost::fid_name(w.fidelity);
    struct Job {
        size_t i = 0;
        uint32_t ibw = 0;
        cost2d::CandKw kw;
        std::optional<std::pair<double, std::vector<cost2d::Chunk>>> r;
    };
    std::vector<Job> jobs;
    for (size_t i = 0; i < as.size(); ++i) {
        if (as[i].alias_of >= 0) {
            continue;  // GCL13: chosen from its alias's searches below
        }
        const auto kw = plan_kw(w, epi, as[i]);
        if (!kw) {
            continue;
        }
        for (uint32_t ibw : as[i].ibws) {
            if (w.Kt / ibw < as[i].min_blocks) {
                continue;
            }
            Job j;
            j.i = i;
            j.ibw = ibw;
            j.kw = *kw;
            j.kw.ibw_only = ibw;
            jobs.push_back(std::move(j));
        }
    }
    const auto mdl = clk::model_ptr();
    const std::optional<uint32_t> room = t_room;
    // GCL2 (FAB's open item, DESIGN.md 2.52): a collective always runs with fabric enabled, and its 2D programs' NoC1
    // in0 reads are split to <= 1 KiB (xfu_in0_sender's amm_dram_read; program_2d's AMM_RD1 on mm2d_in0_sender): price
    // them under the fabric bit, as cost2d prices the split reads of any program built under it
    auto solve = [&](Job& j) {
        const auto& a = as[j.i];
        try {
            j.r = cost2d::plan(w.Kt * 32, a.Nt.value_or(w.Nt) * 32, S, dt, fid, cost2d::Io{true, !a.out_l1, 0, 0, 0, false},
                               a.grid, ccl_cb_budget(), w.tb, std::nullopt, hw::act_cyc_arg(epi.act), a.m_mult, j.kw);
        } catch (const std::exception&) {
            j.r.reset();
        }
    };
    std::atomic<size_t> next{0};
    unsigned k_job = 1;  // PLAN2: each search's threads (its own and k_job - 1 workers for its speculation), set below
    auto work = [&] {
        // PLAN2: each search on its own thread (the searches are the parallel work), or on k_job (CapScope)
        std::optional<plan_pool::NestedScope> nested;
        std::optional<plan_pool::CapScope> cap;
        if (k_job > 1) {
            cap.emplace(k_job);
        } else {
            nested.emplace();
        }
        const FabricScope fab_scope(true);
        const clk::ModelScope clk_scope(mdl);
        const CclRoomScope room_scope(room);
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= jobs.size()) {
                return;
            }
            solve(jobs[k]);  // (solve catches every std::exception: a failed search is no plan, as before)
        }
    };
    // planning runs in the user's process during op dispatch: at most half the cores (and 16); env AMM_PLAN_THREADS=<n>
    // overrides (1: the calling thread only). The plans do not depend on the count (each search is independent and the
    // choice runs in a fixed order; checked at 1 / 2 / 4 / 8 / 14 threads)
    // PLAN2 (DESIGN.md 2.118): AMM_PLAN_THREADS, else half the cores and at most 32 (plan_pool::thread_budget), the
    // searches on at most 16 of them (as before)
    const unsigned budget = plan_pool::thread_budget();
    const unsigned nth = std::min(16U, budget);
    // PLAN2 (DESIGN.md 2.118): the workers are the planner's pool (plan_pool.hpp: kept between calls, so their
    // thread-local memos stay warm), not threads started per call; the same count and the same jobs
    const size_t m = std::min<size_t>(nth, jobs.size() + (alongside ? 1 : 0));
    // PLAN2: the budget's threads beyond the m searches: first the alongside work's planner (price_ag: the split path's
    // plan, on the calling thread: its own speculation, up to its default count), then the searches' own speculation
    // (cost2d's uneven chains), shared evenly. Nested (inside a pool task) every search runs on its own thread only.
    // (Plans do not depend on the counts: every speculation is exact at any thread count.)
    const unsigned spare = plan_pool::t_nested == 0 && budget > m ? budget - unsigned(m) : 0U;
    const unsigned n_al = alongside ? std::min(plan_pool::plan_threads(), 1U + spare) : 0U;
    k_job = m > 0 ? 1U + (spare - (n_al > 0 ? n_al - 1U : 0U)) / unsigned(m) : 1U;
    std::function<void()> along;
    if (alongside) {
        along = [&] {
            std::optional<plan_pool::NestedScope> nested;
            std::optional<plan_pool::CapScope> cap;
            if (n_al > 1) {
                cap.emplace(n_al);
            } else {
                nested.emplace();
            }
            alongside();
        };
    }
    if (m > 1) {  // (the pool holds a worker for every search and every speculation worker at once)
        (void)plan_pool::PlanPool::get(unsigned(m - 1) + (n_al > 0 ? n_al - 1U : 0U) + unsigned(m) * (k_job - 1U));
    }
    plan_pool::par_tasks(unsigned(m > 0 ? m - 1 : 0), work, along);
    std::vector<std::optional<Plan2D>> out(as.size());
    for (size_t i = 0; i < as.size(); ++i) {
        // GCL13: an alias takes its source's jobs whose ibw it lists, in the same order and by the same rule
        const int src = as[i].alias_of >= 0 ? as[i].alias_of : int(i);
        auto& best = out[i];
        for (auto& j : jobs) {
            if (int(j.i) != src) {
                continue;
            }
            if (as[i].alias_of >= 0 && std::find(as[i].ibws.begin(), as[i].ibws.end(), j.ibw) == as[i].ibws.end()) {
                continue;
            }
            const auto& r = j.r;
            if (!r) {
                continue;
            }
            if (as[i].min_blocks >= 3) {
                bool all = true;
                for (const auto& c : r->second) {
                    all = all && c.cfg.l1acc;
                }
                if (!all) {
                    continue;
                }
            }
            if (!best || r->first < best->t) {
                best = Plan2D{r->first, r->second};
            }
        }
    }
    return out;
}

std::optional<Plan2D> plan_2d(const WeightLayout& w, const cost::CostEpi& epi, uint32_t S, const Plan2DArgs& a) {
    return plan_2d_multi(w, epi, S, {a})[0];
}

RTerms rounded_terms(const cost2d::Chunk& c) {
    return RTerms{cost::py_round(c.t_us, 2), cost::py_round(c.terms.fill, 2), cost::py_round(c.terms.out_tail, 2)};
}

// ------------------------------------------------------------------------------------------------ prices
uint32_t gather_tpp(uint32_t tb, uint32_t Ktl, uint32_t kbw, const std::vector<uint32_t>& row_ends, bool mc) {
    kbw = kbw ? kbw : Ktl;  // (Spec: no K blocks = one of the slice's width)
    if (2 * tb > FAB_PAYLOAD_B) {
        return 1;  // GCL3: a float32 x, one 4 KiB tile per packet (the multicast gather does not take it: the caller)
    }
    (void)mc;  // GCL7 (DESIGN.md 2.83): the multicast gather takes 4-tile packets too (a separate multicast increment)
    if (4 * tb > FAB_PAYLOAD_B || debug::get_or("CCL_TPP", "") == "2" || kbw == 0 || Ktl % kbw) {
        return 2;
    }
    uint32_t prev = 0;
    for (uint32_t e : row_ends) {
        if ((uint64_t(e - prev) * kbw) % 4) {
            return 2;
        }
        prev = e;
    }
    return 4;
}

int gather_pkt_flits(uint32_t tpp, uint32_t tb) {
    return int((FAB_HDR_B + tpp * tb + noc::FLIT - 1) / noc::FLIT);
}

LoopCosts LoopCosts::ag(uint32_t tpp, uint32_t tb, uint32_t hdr_b) {
    LoopCosts c = ag();
    if (tpp == 2) {
        if (hdr_b != 0) {  // GCL9 (DESIGN.md 2.89): a 2D header's packet flits
            c.pkt_flits = int((hdr_b + tpp * tb + noc::FLIT - 1) / noc::FLIT);
        }
        return c;  // the stamped 2-tile loops (X8-3), unchanged
    }
    // GCL3 (DESIGN.md 2.55): the loops at tpp tiles per packet: the stamped 2-tile loop times the ratio of the counted
    // typical-path instructions, on the same NoC with the same read commands per tile (a NoC1 reader issues ceil(tb /
    // 1 KiB) commands per tile under the fabric bit, amm_rd1.h; NoC0 one): ret_us[1] carries the NoC1 reader's difference
    const double cm = double((tb + 1023) / 1024) - 1.0;
    const double n0 = XAG_RD_US * XAG_RD_INS[tpp] / XAG_RD_INS[2];
    const double n1 = XAG_RD_US * (XAG_RD_INS[tpp] + double(tpp) * cm * XAG_RD_CMD_INS[tpp]) /
                      (XAG_RD_INS[2] + 2.0 * cm * XAG_RD_CMD_INS[2]);
    c.rd_us = n0;
    c.ret_us = {0.0, n1 - n0};
    c.snd_us = XAG_SND_US * (XAG_SND_INS[tpp] + (tpp == 4 ? XAG4_INC_INS / XAG_CH : 0.0)) / XAG_SND_INS[2];
    c.pkt_flits = hdr_b != 0 ? int((hdr_b + tpp * tb + noc::FLIT - 1) / noc::FLIT) : gather_pkt_flits(tpp, tb);
    return c;
}

bool gather_row4(uint32_t tpp, uint32_t kbw) {
    return tpp == 4 && kbw % 4 == 0 && debug::get_or("CCL_ROW4", "1") == "1";
}

bool gather_row2(const RingGeo* ring, uint32_t tpp, bool mc) {
    return ring != nullptr && tpp == 2 && !mc && ring4(*ring) && !ring->galaxy && !ring->f2d &&
           debug::get_or("CCL_ROW2", "1") != "0";
}

double gather_rd_us(uint32_t tpp, uint32_t tb, int rd_noc, bool row4, bool row2) {
    // GCL3 (DESIGN.md 2.55): the reader's typical per-packet path, counted instructions at the stamped 2-tile loop's
    // cycles per instruction (XAG_RD_US over its 163, one read command per tile); a NoC1 reader under the fabric bit
    // issues ceil(tb / 1 KiB) commands per tile (amm_rd1.h)
    const double cm = rd_noc == 1 ? double((tb + 1023) / 1024) - 1.0 : 0.0;
    if (row4 && tpp == 4) {
        return XAG_RD_US * (XAG_RD_INS4R + double(tpp) * cm * XAG_RD_CMD_INS4R) / XAG_RD_INS[2];
    }
    if (row2 && tpp == 2) {  // GCL13 (DESIGN.md 2.109): the 2-tile row form
        return XAG_RD_US * (XAG_RD_INS2R + double(tpp) * cm * XAG_RD_CMD_INS2R) / XAG_RD_INS[2];
    }
    return XAG_RD_US * (XAG_RD_INS[tpp] + double(tpp) * cm * XAG_RD_CMD_INS[tpp]) / XAG_RD_INS[2];
}

LoopCosts fused_ag_loops(uint32_t tpp, uint32_t tb, const RingGeo* ring) {
    LoopCosts c = LoopCosts::ag(tpp, tb, ring != nullptr ? ring->hdr_b : 0u);  // (GCL9: the 2D header's flits)
    // GCL6 (DESIGN.md 2.80, §4 GCL6-1): the placement ranked by the packet time fused_of charges it: the 2-tile reader
    // with its NoC1 split (gather_rd_us; LoopCosts::ag keeps the stamped 2-tile loop), the NoC1 senders with the incoming
    // payload writes on their links (rx_wr_flits). On QB2's ring only: on a Galaxy group NoC1 senders run ~0.315 us per
    // packet (GCL3 292054 q_gdn_out bf16 4096 860 vs 743 us; GCL5 295535 flux_o_n8_full 12 x 8 433 vs 6 x 8 380.5),
    // which is X9's M1 (chained wormhole blocking on one held static VC with the router's writes), not max-min sharing
    // and not the 2D program's flows; no structural rule separates it from QB2's M1-free picks (GCL8, DESIGN.md 2.80;
    // the closed-form M1 price is §4 GCL8-1), so the Galaxy keeps GCL3's ranking. Debug hook CCL_PLRD=1 / 0 forces it
    // on / off (A / B)
    const std::string h = debug::get_or("CCL_PLRD", "");
    const bool on = h.empty() ? (ring != nullptr && !ring->galaxy) : h == "1";  // (QB2's ring; any Galaxy group: off)
    // GCL8 (DESIGN.md 2.80): on a Galaxy group, no senders on shared routes, either NoC (M1: GCL5 295752 flux_o_n8_full
    // 12 x 8 row + NoC1 432-433 vs 6 x 8 rows + NoC0 380-381 us, every dtype / scalar; GCL3 292054 q_gdn_out 860 vs 743;
    // GCL5 295813 12 x 8 row + NoC0 415 / 421.8 vs 381 / 393.3): a structural avoidance rule, not a price; a plan with
    // no unshared placement is not a fused plan; §4 GCL8-1 (a closed-form M1 price or distinct sender VCs) would lift it.
    // Debug hook CCL_M1R=0 drops the rule (A / B: the GCL6 picks)
    c.no_shared = ring != nullptr && ring->galaxy && debug::get_or("CCL_M1R", "1") != "0";
    if (on) {
        if (tpp == 2) {
            // GCL13 (DESIGN.md 2.109): the row form's counted reader where it runs (QB2's ring)
            const bool r2 = gather_row2(ring, tpp, false);
            if (r2) {
                c.rd_us = gather_rd_us(2, tb, 0, false, true);
                c.mix_rd1_us = XAG_MIX_RD1_CYC / (F_LOOP_GHZ * 1e3);  // GCL14: measured in the mixed form
            }
            c.ret_us = {0.0, gather_rd_us(2, tb, 1, false, r2) - gather_rd_us(2, tb, 0, false, r2)};
        }
        c.rx_wr_flits = int(tpp) * int(noc::wr_flits(double(tb)));
    }
    // GCL14 (DESIGN.md 2.109): the mixed sender NoCs with the far split, on QB2's ring at 2 tiles per packet (the callers
    // drop it for the multicast gather and any interleave but the full one: XAG_FSPLIT's scope). Debug hook CCL_XMIX=0:
    // not offered (A / B)
    c.xnoc = on && tpp == 2 && ring != nullptr && ring4(*ring) && !ring->galaxy && !ring->f2d &&
             debug::get_or("CCL_XMIX", "1") != "0";
    return c;
}

uint32_t gather_stream_packets(uint32_t Mt, uint32_t Ktl, uint32_t L, uint32_t tpp) {
    const int64_t P = int64_t(Mt) * Ktl / tpp;
    const int64_t na = cdiv(P, L);
    return uint32_t(na + cdiv(na, 2));
}

std::vector<uint32_t> gate_arrivals(
    uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t rows0, uint32_t L, std::optional<uint32_t> segk_, uint32_t tpp) {
    const int64_t LL = L, TP = tpp;  // GCL3: packets of tpp tiles
    auto lc = [&](int64_t b) -> int64_t { return b > 0 ? floordiv(b + LL - 1, LL) : 0; };
    const int64_t nkb = Ktl / kbw;
    const int64_t np_ = int64_t(rows0) * Ktl / TP;
    std::vector<uint32_t> out;
    const uint32_t segk =
        segk_.has_value() ? *segk_ : ((ilv != 2 || int64_t(rows0) * kbw / (TP * LL) >= SEGK_MIN_PKTS) ? 0 : 1);
    auto push = [&](int64_t v) { out.push_back(uint32_t(v)); };
    if (ilv == 2 && segk == 1) {
        const int64_t ppb = int64_t(rows0) * kbw / TP;
        const int64_t na = lc(np_);
        const int64_t h = lc(floordiv(np_ + 1, 2));
        const int64_t nb = std::max(h, na - h);
        for (int64_t kb = 0; kb < nkb; ++kb) {
            push(lc((kb + 1) * ppb));
            push(lc((kb + 1) * ppb));
            push(na + nb);
        }
        return out;
    }
    if (ilv == 2) {
        const int64_t nps = int64_t(rows0) * kbw / TP;
        int64_t seq = 0;
        for (int64_t kb = 0; kb < nkb; ++kb) {
            const int64_t na = lc((kb + 1) * nps) - lc(kb * nps);
            int64_t nb = lc(kb * nps + floordiv(nps + 1, 2)) - lc(kb * nps);
            nb = std::max(nb, na - nb);
            push(seq + na);
            push(seq + na);
            push(seq + na + nb);
            seq += na + nb;
        }
        return out;
    }
    const int64_t na = lc(np_);
    const int64_t h = lc(floordiv(np_ + 1, 2));
    const int64_t nb = std::max(h, na - h);
    if (ilv == 1) {
        const int64_t ppb = int64_t(rows0) * kbw / TP;
        for (int64_t kb = 0; kb < nkb; ++kb) {
            push(lc((kb + 1) * ppb));
            push(lc((kb + 1) * ppb));
        }
        for (int64_t kb = 0; kb < nkb; ++kb) {
            push(na + nb);
        }
        return out;
    }
    for (int64_t i = 0; i < 2 * nkb; ++i) {
        push(na);
    }
    for (int64_t i = 0; i < nkb; ++i) {
        push(na + nb);
    }
    return out;
}

std::array<uint32_t, 2> xsplit_seq(
    const std::vector<uint32_t>& ends, uint32_t Ktl, uint32_t nsub, uint32_t L, uint32_t tpp, uint32_t fs) {
    // xag_common.h: sub-block i of chunk c has s_np = (RE[c + 1] - RE[c]) Ktl / nsub / TPP packets from s_p0; link 0's
    // share of a span [b0, b1) is lc(b1) - lc(b0) (link_count, ceil(b / L)); the forward worker forwards the first
    // s_split(np) of them (fs / 256 rounded up; 0: (np + 1) / 2), the backward worker the rest
    const int64_t LL = L;
    auto lc = [&](int64_t b) -> int64_t { return b > 0 ? floordiv(b + LL - 1, LL) : 0; };
    auto split = [&](int64_t np) -> int64_t { return fs == 0 ? floordiv(np + 1, 2) : floordiv(np * fs + 255, 256); };
    int64_t s0 = 0, s1 = 0, re = 0;
    for (const uint32_t e : ends) {
        const int64_t np = (int64_t(e) - re) * Ktl / nsub / tpp;
        for (uint32_t i = 0; i < nsub; ++i) {
            const int64_t p0 = re * Ktl / tpp + int64_t(i) * np;
            const int64_t na = lc(p0 + np) - lc(p0), nl = lc(p0 + split(np)) - lc(p0);
            s0 += na + nl;
            s1 += na + (na - nl);
        }
        re = e;
    }
    return {uint32_t(s0), uint32_t(s1)};
}

std::vector<std::array<uint32_t, 2>> gate_arrivals_x(
    uint32_t Ktl, uint32_t kbw, uint32_t rows0, uint32_t L, std::optional<uint32_t> segk_, uint32_t tpp, uint32_t fs) {
    // gate_arrivals' ilv 2 events per K block (slice 1: the forward worker's own segment, G block 1; slice 2: the
    // backward worker's, block 2; slice 3: both forwarded shares, block 3), on each direction's own sequence
    const int64_t LL = L, TP = tpp;
    auto lc = [&](int64_t b) -> int64_t { return b > 0 ? floordiv(b + LL - 1, LL) : 0; };
    auto split = [&](int64_t np) -> int64_t { return fs == 0 ? floordiv(np + 1, 2) : floordiv(np * fs + 255, 256); };
    const int64_t nkb = Ktl / kbw;
    const uint32_t segk = segk_.has_value() ? *segk_ : (int64_t(rows0) * kbw / (TP * LL) >= SEGK_MIN_PKTS ? 0 : 1);
    std::vector<std::array<uint32_t, 2>> out;
    auto push = [&](int64_t a, int64_t b) { out.push_back({uint32_t(a), uint32_t(b)}); };
    if (segk == 1) {
        const int64_t np_ = int64_t(rows0) * Ktl / TP, ppb = int64_t(rows0) * kbw / TP;
        const int64_t na = lc(np_), h0 = lc(split(np_));
        for (int64_t kb = 0; kb < nkb; ++kb) {
            push(lc((kb + 1) * ppb), 0);
            push(0, lc((kb + 1) * ppb));
            push(na + h0, na + (na - h0));
        }
        return out;
    }
    const int64_t nps = int64_t(rows0) * kbw / TP;
    int64_t q0 = 0, q1 = 0;
    for (int64_t kb = 0; kb < nkb; ++kb) {
        const int64_t na = lc((kb + 1) * nps) - lc(kb * nps);
        const int64_t h0 = lc(kb * nps + split(nps)) - lc(kb * nps);
        push(q0 + na, 0);
        push(0, q1 + na);
        push(q0 + na + h0, q1 + na + (na - h0));
        q0 += na + h0;
        q1 += na + (na - h0);
    }
    return out;
}

// GCL: the general gather (any group, ring or line): per die, the gate arrival counts of every remote gather K block
// in G order (kb-major, then G block 1..n-1), each the slowest contributing worker's count at the event that opens
// it (xag_common.h ev_thr, link 0: the most packets), and the longest worker sequence (sent or received packets).
namespace {
struct GenArr {
    std::vector<uint32_t> arr;
    uint32_t seq = 0;
};
// mc: the multicast gather (xag_common.h XAG_MC): every source's own packets counted on their own counter (a source's
// count at the event, not a forwarding sequence); seq = one slice's link packets
GenArr gate_arrivals_gen(const RingGeo& g, uint32_t r, uint32_t Ktl, uint32_t kbw, uint32_t rows0, uint32_t Mt,
                         uint32_t L, bool mc = false, uint32_t tpp = 2, std::optional<uint32_t> segk_ = std::nullopt) {
    const int64_t LL = L, TP = tpp;  // GCL3: packets of tpp tiles
    auto lc = [&](int64_t b) -> int64_t { return b > 0 ? floordiv(b + LL - 1, LL) : 0; };
    const int64_t nkb = Ktl / kbw;
    const uint32_t segk =
        segk_.has_value() ? *segk_ : (int64_t(rows0) * kbw / (TP * LL) >= SEGK_MIN_PKTS ? 0 : 1);  // (GCL12: priced)
    const auto bt = block_table(g, r);
    const WorkerSeg ws[2] = {worker_seg(g, r, 0), worker_seg(g, r, 1)};
    GenArr out;
    // sequence lengths over the whole call (all chunks): per sub-block A = na, a half = max(h, na - h)
    const int64_t P = int64_t(Mt) * Ktl / TP, na_all = lc(P), h_all = lc(floordiv(P + 1, 2));
    const int64_t nb_all = std::max(h_all, na_all - h_all);
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t nseg : {ws[d].nss, ws[d].nsr}) {
            const int64_t c = nseg == 0 ? 0 : (ws[d].half && nseg > 1 ? (nseg - 1) * na_all + nb_all : nseg * na_all);
            out.seq = std::max<uint32_t>(out.seq, uint32_t(mc ? (nseg ? na_all : 0) : c));
        }
    }
    auto cnt = [&](int64_t na, int64_t nb, uint32_t nseg, bool half) -> int64_t {
        return nseg == 0 ? 0 : (half && nseg > 1 ? (nseg - 1) * na + nb : nseg * na);
    };
    const int64_t nps = int64_t(rows0) * kbw / TP, np0 = int64_t(rows0) * Ktl / TP;
    int64_t rseq[2] = {0, 0};
    for (int64_t kb = 0; kb < nkb; ++kb) {
        int64_t na, nb;
        if (segk == 0) {
            na = lc((kb + 1) * nps) - lc(kb * nps);
            nb = lc(kb * nps + floordiv(nps + 1, 2)) - lc(kb * nps);
        } else {
            na = lc(np0);
            nb = lc(floordiv(np0 + 1, 2));
        }
        nb = std::max(nb, na - nb);
        for (const auto& b : bt) {
            int64_t need = 0;
            for (uint32_t d = 0; d < 2; ++d) {
                if (!((b.dirs >> d) & 1u)) {
                    continue;
                }
                const bool hl = ws[d].half && b.seg > 0 && b.seg + 1 == ws[d].nsr;
                int64_t v;
                if (mc) {  // the source's own count: its sub-blocks through kb (the farthest a half)
                    const bool far = ws[d].half && b.seg + 1 == ws[d].nsr;
                    v = segk == 0 ? (kb + 1) * (far ? nb : na) : (far ? nb : lc((kb + 1) * nps));
                } else if (segk == 0) {
                    v = rseq[d] + (hl ? int64_t(b.seg) * na + nb : int64_t(b.seg + 1) * na);
                } else {
                    v = hl ? cnt(na, nb, ws[d].nsr, ws[d].half) : int64_t(b.seg) * na + lc((kb + 1) * nps);
                }
                need = std::max(need, v);
            }
            out.arr.push_back(uint32_t(need));
        }
        if (segk == 0) {
            for (uint32_t d = 0; d < 2; ++d) {
                rseq[d] += cnt(na, nb, ws[d].nsr, ws[d].half);
            }
        }
    }
    return out;
}
}  // namespace

double tt_rs_us(uint32_t S) {
    static constexpr std::array<std::pair<uint32_t, double>, 6> TT{
        {{32, 12.24}, {128, 19.07}, {512, 50.13}, {1024, 93.40}, {2048, 179.66}, {4096, 363.2}}};
    if (S <= TT[0].first) {
        return TT[0].second;
    }
    for (size_t i = 0; i + 1 < TT.size(); ++i) {
        const auto [s0, t0] = TT[i];
        const auto [s1, t1] = TT[i + 1];
        if (S <= s1) {
            return t0 + (t1 - t0) * double(int64_t(S) - int64_t(s0)) / double(int64_t(s1) - int64_t(s0));
        }
    }
    return TT.back().second * double(S) / double(TT.back().first);
}

double split_us(double t_amm, uint32_t S) { return t_amm + tt_rs_us(S); }

// GCL2 (FIT2, 2026-12-17): the 8 channels at the GDDR channel's rate for the collectives' 2 KiB pages (bf16 tiles:
// the partials, the received blocks, the outputs), noc::CH_GBPS x req_eff(2048) = 63.3 x 0.99 = 62.7 GB/s each,
// bytes per us; it replaces the fitted CH_PG_GBPS 54.5 (cost2d)
double dram_bw() { return 8 * noc::CH_GBPS * req_eff(2048.0) * 1e3; }

std::pair<std::pair<uint64_t, uint64_t>, std::pair<uint64_t, uint64_t>> rs_phase_rw(
    const WeightLayout& w, uint32_t Nb, uint32_t Mt, bool stash, uint32_t rs_reads) {
    const uint64_t Nbt = Nb / 32;
    const uint64_t wq = uint64_t(w.Kt) * Nbt * w.tb;
    const uint64_t act = uint64_t(Mt) * w.Kt * 2048;
    const uint64_t part = uint64_t(Mt) * Nbt * 2048;
    // of the rs_reads partial-sized RS moves one is a write (the router's R into this die), the rest reads (X9)
    return {{wq + act, part}, {wq + (stash ? 0 : act) + (rs_reads - 1) * part, part + part}};
}

std::pair<uint64_t, uint64_t> rs_phase_bytes(const WeightLayout& w, uint32_t Nb, uint32_t Mt, bool stash, uint32_t rs_reads) {
    const auto [p0, p1] = rs_phase_rw(w, Nb, Mt, stash, rs_reads);
    return {p0.first + p0.second, p1.first + p1.second};
}

bool stash_fits(const cost2d::Chunk& c, const WeightLayout& w) {
    const int64_t nb = std::max<int64_t>(w.Kt / c.cfg.ibw, 1);
    const int64_t pcm = c.cfg.pcm, pcn = c.cfg.pcn, ibw = c.cfg.ibw;
    const int64_t stash = cdiv(nb, c.cfg.grid_x) * pcm * ibw * 2048;
    const int64_t cbs = 3 * pcm * ibw * 2048 + 3 * pcn * ibw * int64_t(w.tb) + pcm * pcn * (4096 + 2048);
    return cbs + stash <= int64_t(ccl_cb_budget());
}

double dram_us(double rd, double wr, double f) {
    return pmax((rd + wr) / dram_bw(), wr / 2048 * WR_DOOR_CYC / (8 * f * 1e3));
}

ChunkAt chunk_at(const WeightLayout& w, const cost::CostEpi& epi, const cost2d::Chunk& c, double f) {
    cost2d::Cfg cfg = c.cfg;  // as _cfg_out leaves it: Nt_full dropped (-> the chunk's Nt), the chunk's nt0
    cfg.Nt_full = 0;
    cfg.nt0 = c.nt0;
    const auto [T, tm] = cost2d::estimate(c.Mt, w.Kt, c.Nt, cost::dtype_name(w), cost::fid_name(w.fidelity), cfg,
                                          cost2d::Io{true, true, 0, 0, 0, false}, w.tb, 0.0, hw::act_cyc_arg(epi.act), f);
    return ChunkAt{T, tm.fill, tm.out_tail, tm.busy};
}

double rs_busy(const WeightLayout& w, uint32_t Mt, uint32_t Nbt, bool stash, int64_t dram_parts, int64_t noc_parts,
               int64_t restash) {
    const int64_t part = int64_t(Mt) * Nbt * 2048;
    const int64_t act = int64_t(Mt) * w.Kt * 2048;
    return cost2d::dram_cyc_per_b() * double(dram_parts * part - (stash ? restash * act : 0)) +
           cost2d::noc_cyc_per_b() * double(noc_parts) * double(part);
}

namespace {
// _call_clock: the AICLK fixed point of a call: call(f) -> (span, busy, activity window, detail)
template <typename D>
struct CallSt {
    double busy = 0, window = 0;
    D det;
};
template <typename D, typename Call>
clk::SolveResult<CallSt<D>> call_clock(const WeightLayout& w, Call call) {
    const std::string dt = cost::dtype_name(w), fid = cost::fid_name(w.fidelity);
    auto run = [&](double f) { return call(f); };
    auto act = [&](double, const CallSt<D>& st, double) { return clk::clock(dt, fid, st.busy / (st.window * 1e3)); };
    return clk::solve_clock<CallSt<D>>(run, act, clk::F_MAX, 5e-4, 10, 0.0);
}
}  // namespace

AgPrice price_ag(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t S,
    const AmmPlan& amm, const RingGeo* ring, const cost::Geometry* geo, bool out_l1, bool kbw_free) {
    const uint32_t Mt = S / 32;
    // GCL13 (DESIGN.md 2.109): the gather K block width free on QB2's 4-die ring (a natural weight, the full interleave);
    // debug hook CCL_KBWF=0: the weight's kbw only (A / B)
    const bool kfree = kbw_free && ring != nullptr && ring4(*ring) && !ring->galaxy && !ring->f2d && ilv == 2 &&
                       debug::get_or("CCL_KBWF", "1") != "0";
    std::vector<uint32_t> ibws;
    for (uint32_t d : divisors(kfree ? Ktl : kbw)) {
        // GCL13: under kfree every in0 K block of the slice up to max(KFREE_IBW_MAX, kbw) tiles (planning time: each
        // ibw is one cost2d search per orientation)
        if ((kfree ? Ktl : kbw) % d == 0 && (!kfree || d <= std::max(KFREE_IBW_MAX, kbw))) {
            ibws.push_back(d);
        }
    }
    Plan2DArgs a;
    a.ibws = ibws;
    a.grid = mm_grid(ring);
    a.out_l1 = out_l1;  // GCL2: an L1 interleaved output
    // GCL6 (DESIGN.md 2.80): the fused AG's 2D plan in either orientation (build_fused_ag places the in0 senders / gate
    // cores in column 0 or row 0); debug hook CCL_TR=0: untransposed only (A / B); CCL_TR=2: transposed only (GCL5-FB)
    // Each orientation's matmul-cheapest plan is priced fused: the orientation moves the gate cores and the matmul's
    // rows per in0 sender, so the matmul-cheaper one is not always the fused-cheaper (Galaxy q_gdn_out bf8: the
    // transposed plan's matmul is cheaper, its fused price higher)
    const bool tr_ok = debug::get_or("CCL_TR", "1") != "0";
    // GCL8 (DESIGN.md 2.80, planning time): both orientations' searches in parallel, the split path's plan (amm) on
    // this thread meanwhile
    std::vector<Plan2DArgs> as{a};
    if (tr_ok) {
        Plan2DArgs at = a;
        at.tr = true;
        at.tr_only = true;
        as.push_back(at);
    }
    // GCL13 (DESIGN.md 2.109): under kfree the weight's own ibws (divisors of kbw) are priced too, before the full set:
    // the same searches restricted (plan_2d_multi alias_of, no search of their own), so the head's plans and kbw stay
    // candidates (the fused price never above the head's) and a tie keeps them
    const size_t nas = as.size();
    if (kfree) {
        std::vector<uint32_t> hib;
        for (uint32_t d : divisors(kbw)) {
            if (kbw % d == 0) {
                hib.push_back(d);
            }
        }
        for (size_t i = 0; i < nas; ++i) {
            Plan2DArgs h = as[i];
            h.ibws = hib;
            h.alias_of = int(i);
            as.push_back(h);
        }
    }
    // PLAN2 (DESIGN.md 2.118): the searches again on a grid one column narrower (below: a candidate with no fused
    // price), each orientation, also one-chunk, planned with these when the thread budget holds every search on a
    // thread of its own (a Galaxy host): the same args, so the same plans; else searched below where needed
    const bool rule = ring != nullptr && geo != nullptr &&
                      fused_ag_loops(2, hw::dt_tile_bytes(epi.idt, 32), ring).no_shared;
    auto narrow = [&](bool tr, bool one) {
        Plan2DArgs x = a;
        x.tr = tr;
        x.tr_only = x.tr;
        x.one_chunk = one;
        x.grid = {a.grid.first - 1, a.grid.second};
        return x;
    };
    const size_t nspec = tr_ok ? 4 : 2, n_first = as.size();
    const bool redo_ahead = rule && a.grid.first > 1 &&
                            (n_first + nspec) * a.ibws.size() + 1 <= plan_pool::thread_budget();
    if (redo_ahead) {
        for (const bool tr : {false, true}) {
            for (const bool one : {false, true}) {
                if (tr && !tr_ok) {
                    continue;
                }
                as.push_back(narrow(tr, one));
            }
        }
    }
    auto ahead_of = [&](const Plan2DArgs& x) {  // (the index of x's plan among the searches ahead)
        return n_first + (x.tr ? 2 : 0) + (x.one_chunk ? 1 : 0);
    };
    double t_full = INF;
    auto ps = plan_2d_multi(w, epi, S, as, [&] {
        try {
            t_full = amm(S).t_us;
        } catch (const std::exception&) {
            t_full = INF;
        }
    });
    auto p_best = std::move(ps[0]);  // untransposed
    std::optional<Plan2D> p_tr;
    if (tr_ok) {
        p_tr = std::move(ps[1]);
    }
    // GCL13: the head-ibw plans (kfree), each orientation's
    std::optional<Plan2D> p_hb, p_ht;
    if (kfree) {
        p_hb = std::move(ps[nas]);
        if (tr_ok) {
            p_ht = std::move(ps[nas + 1]);
        }
    }
    // GCL15 (DESIGN.md 2.114): on QB2's 4-die ring (a collective plans under the fabric bit), with more activation
    // rows per die than weight columns (S > N), an untransposed candidate whose in0 senders bind (its 2D price exposes
    // in0 time: Terms::exp_in0 > 0) is not priced where a transposed plan exists (add_cand below). Untransposed, the
    // in0 senders (column 0, NoC1, the bit's 1 KiB commands) take their west-door responses round each grid row
    // westward and multicast the in0 blocks the same way (H_WRONG): the NoC1 row links the fabric routers' DRAM writes
    // (the gather's receive floor) cross. When that loop binds it keeps the links busy throughout and the gather
    // slows; with slack (exp_in0 0) it does not. QB2 302292 (HOST_FMAX 850), flux_o bf16 S 8192, untransposed 8x9 (in0
    // exposed): gather 295-342 cycles per packet against 247-288 transposed on the same dies, call 998 / 864 us,
    // priced 849.7 / 844.2; 302534 (1000 MHz): the untransposed plans without in0 exposure (wan_o S 2048 / 4096,
    // q4_gdn_out bf8 S 4096) measured 1.7-7.6 % faster than transposed. Unpriced (the gather's link law has no in0
    // term). Transposed, in0 runs on NoC0 down the columns. Debug hook CCL_TRS=0: off (A / B)
    auto in0x = [](const std::optional<Plan2D>& p) {
        return p && !p->chunks.empty() && !p->chunks[0].cfg.tr &&
               std::any_of(p->chunks.begin(), p->chunks.end(),
                           [](const cost2d::Chunk& c) { return c.terms.exp_in0 > 0.0; });
    };
    const bool tr_s = tr_ok && p_tr && ring != nullptr && ring4(*ring) && !ring->galaxy && !ring->f2d && S > w.N &&
                      debug::get_or("CCL_TRS", "1") != "0";
    if (tr_ok && p_tr && debug::get_or("CCL_TR", "1") == "2") {
        p_best = std::move(p_tr);
        p_tr.reset();
    }
    if (!p_best) {
        p_best = p_tr;
        p_tr.reset();
    }
    // GCL3 (DESIGN.md 2.55): the matmul-cheapest plan may chunk M (or N); a later chunk's program starts only when the
    // first program (which carries the gather workers) ends, i.e. after the whole gather, so a gather-bound call pays
    // its later chunks after the gather. The one-chunk plan, where one exists, is priced too; the fused price takes the
    // cheaper of the two (the matmul-cheapest on a tie) (GCL6: of the three, either orientation's, untransposed first)
    // (GCL6: each orientation's own one-chunk plan: a one-chunk search over both returns the matmul-cheaper one only)
    std::optional<Plan2D> p_one, p_one_t;
    if (p_best && p_best->chunks.size() > 1) {
        Plan2DArgs a1 = a;
        a1.one_chunk = true;
        a1.tr = p_best->chunks[0].cfg.tr;
        a1.tr_only = a1.tr;
        p_one = plan_2d(w, epi, S, a1);
    }
    if (p_tr && p_tr->chunks.size() > 1) {
        Plan2DArgs a1 = a;
        a1.one_chunk = true;
        a1.tr = true;
        a1.tr_only = true;
        p_one_t = plan_2d(w, epi, S, a1);
    }
    const bool gn = ring != nullptr && gen(*ring);  // GCL: any group but the 4-die ring
    // GCL7 (DESIGN.md 2.83): the gathers the fused path may run (store-and-forward, multicast on a line). GCL13 (DESIGN.md
    // 2.109): on the 4-die ring too (its multicast gather is the general kernels' with n = 4, which run the full
    // interleave only: ilv 2)
    GatherKinds kinds;
    if (gn || (ring != nullptr && ring4(*ring) && ilv == 2)) {
        kinds = gather_kinds(*ring, hw::dt_tile_bytes(epi.idt, 32));
    }
    // GCL3: the packet sizes. The split's standalone gather: one row chunk, store-and-forward; the fused gather: the
    // plan's row chunks as plan_fused_ag sets them (contiguous M chunks, else one)
    const uint32_t tb = hw::dt_tile_bytes(epi.idt, 32);
    const uint32_t tpp_s = gather_tpp(tb, Ktl, kbw, {Mt}, false);
    // GCL3: the standalone gather's packet time (senders on NoC0, readers on NoC1: build_all_gather's swap; offline the
    // fused gather's too): its 4-stream cap T_PKT_US (X3), or the loops at tpp tiles per packet, the slower
    auto pkt_t = [&](uint32_t tpp, uint32_t kbw) {
        const LoopCosts a = LoopCosts::ag(tpp, tb, ring != nullptr ? ring->hdr_b : 0u);
        // the 2-tile loop is the stamped one (XAG_RD_US was stamped on this standalone gather, X7); a 1- / 4-tile reader
        // has no stamp of its own: its counted path at the stamp's cycles per instruction (gather_rd_us, the NoC1 split
        // included); GCL3 292068: bf8 q_attn_qkv S 1024 split measured 288 us, priced 243 with the 2-tile ratio form
        if (tpp == 2) {
            return pmax(pmax(T_PKT_US, a.rd_us + a.ret_us[1]), a.snd_us);
        }
        return pmax(pmax(T_PKT_US, gather_rd_us(tpp, tb, 1, gather_row4(tpp, kbw))), a.snd_us);
    };
    uint32_t npk = gather_stream_packets(Mt, Ktl, 2, tpp_s);
    if (gn) {  // the longest worker sequence over the group's dies (store-and-forward)
        npk = 0;
        for (uint32_t r = 0; r < ring->n; ++r) {
            npk = std::max(npk, gate_arrivals_gen(*ring, r, Ktl, kbw, Mt, Mt, ring->L, false, tpp_s).seq);
        }
    }
    // the split's standalone gather, as before (senders on NoC0, readers on NoC1: build_all_gather's swap)
    const double t_g = T0_US + npk * pkt_t(tpp_s, kbw);
    AgPrice out;
    out.gather = t_g;
    out.split = t_g + t_full;
    if (!p_best) {
        out.fused = INF;
        return out;
    }
    out.planned = true;
    out.amm_full = t_full;
    // GCL12 (DESIGN.md 2.100): sk -1 = the forwarding granularity by Spec's packet-count rule; 0 = per K block with
    // the forwarding bubble FWD_BUBBLE_US per forwarded segment start (priced beside the rule's on a 2D torus ring)
    // GCL13 (DESIGN.md 2.109): the gather K block width fused_of prices at (kbw, or each candidate under kfree)
    uint32_t kb = kbw;
    auto fused_of = [&](const Plan2D& pl, AgPrice& o, bool mc, int sk) {
        const auto& chunks = pl.chunks;
        std::vector<uint32_t> ends;
        uint32_t at = 0;
        bool ok = true;
        for (const auto& c : chunks) {
            ok = ok && c.mt0 == at;
            at = c.mt0 + c.Mt;
            ends.push_back(at);
        }
        const uint32_t tpp_f =
            gather_tpp(tb, Ktl, kb, (ok && at == Mt && ends.size() <= 4) ? ends : std::vector<uint32_t>{Mt}, mc);
        uint32_t npk_f = gather_stream_packets(Mt, Ktl, 2, tpp_f);
        // GCL13 (DESIGN.md 2.109): the general gather's arrivals (every group's but the 4-die ring's store-and-forward)
        const bool gm = ring != nullptr && gen_of(*ring, mc);
        if (gm) {  // (fused: store-and-forward or multicast)
            npk_f = 0;
            for (uint32_t r = 0; r < ring->n; ++r) {
                npk_f = std::max(npk_f, gate_arrivals_gen(*ring, r, Ktl, kb, Mt, Mt, ring->L, mc, tpp_f).seq);
            }
        }
        double tp = pkt_t(tpp_f, kb);  // X9: the FusedAG placement's packet time; offline the standalone form
        // GCL14 (DESIGN.md 2.109): a mixed-NoC placement: each direction's packet time and the far split
        bool xm = false;
        std::array<double, 2> tdx{0.0, 0.0};
        uint32_t fsx = 0;
        if (ring != nullptr && geo != nullptr) {
            uint32_t gx = 0, gy = 0;
            for (const auto& c : chunks) {
                gx = std::max(gx, c.cfg.grid_x);
                gy = std::max(gy, c.cfg.grid_y);
            }
            LoopCosts lc = fused_ag_loops(tpp_f, tb, ring);  // (GCL6: the consistent ranking on the 4-die ring)
            lc.xnoc = lc.xnoc && !mc && ilv == 2;  // GCL14: XAG_FSPLIT's scope (plan_fused_ag: the same)
            const auto pl_w = choose_workers(*ring, *geo, {gx, gy}, ring->L, lc);
            if (!(pl_w.t_pair < INF)) {  // GCL8 (DESIGN.md 2.80): no placement the Galaxy rule allows: not a fused plan
                o.fused = INF;
                return;
            }
            tp = pl_w.t_pair;
            if (place_mixed(pl_w.noc)) {
                // GCL14: each direction's packet time as choose_workers priced it (its reader included)
                xm = true;
                fsx = pl_w.fsplit;
                tdx = pl_w.td;
            } else {
                // GCL3 (DESIGN.md 2.55): the chosen placement's reader at its counted cost on its NoC, the KRN NoC1 split
                // included (gather_rd_us); the placement choice itself is unchanged
                tp = pmax(tp, gather_rd_us(tpp_f, tb, 1 - pl_w.noc, gather_row4(tpp_f, kb), gather_row2(ring, tpp_f, mc)));
            }
        }
        const uint32_t rows0 = (chunks.size() > 1 && chunks[0].nt0 == 0 && chunks[0].mt0 == 0) ? chunks[0].Mt : Mt;
        const uint32_t nkb = Ktl / kb;
        if (sk == 0) {
            // GCL12 (DESIGN.md 2.100): per K block only where a K block's forwarded half is visible before the K block
            // ends: the forward worker forwards the upstream's first half of each K block's packets, which an arrival
            // increment (every XAG_CH packets) shows before the K block's last packet only if ceil(half / CH) CH <
            // the packets per link per K block; else every forwarded share waits for the whole upstream K block and
            // its flushed increment (298332: 8 packets per K block lose 4-6 %, 12 / 16 / 32 win 3-15 %)
            const int64_t ppkb = int64_t(rows0) * kb / (int64_t(tpp_f) * ring->L);
            const int64_t ch = int64_t(XAG_CH), half = (ppkb + 1) / 2;
            if (!(((half + ch - 1) / ch) * ch < ppkb)) {
                o.fused = INF;
                return;
            }
        }
        // GCL multicast: a source's packet also waits for the busiest link of its path, which carries every stream
        // crossing it (ring: n / 2 - 1 full slices and a half per link; line: up to n - 1), each packet a 4 KB wire time
        const double spl = !mc ? 0.0 : (ring->ring ? double(ring->n) / 2.0 - 0.5 : double(ring->n - 1));
        // GCL7 (DESIGN.md 2.83): a packet's payload (tpp tiles)
        const uint32_t pkt_b = tpp_f * tb;
        // the fused call at AICLK f: the matmul chunks re-priced at f (chunk_at), the gather's loops at F_LOOP_GHZ / f
        struct FDet {
            double t_red = 0, g = 0, stall = 0;
        };
        auto call = [&](double f) {
            const double sc = F_LOOP_GHZ / f;
            double t_red = 0.0, busy = 0.0, t0 = 0.0;
            for (size_t i = 0; i < chunks.size(); ++i) {
                const auto at = chunk_at(w, epi, chunks[i], f);
                t_red += at.t_us;
                busy += at.busy;
                if (i == 0) {
                    t0 = at.t_us;
                }
            }
            double stall = 0.0;
            // us per counted packet at f; GCL7: a multicast source's packet at the slower of its worker's loops and
            // the busiest link's spl packets (each the slower of the hop's forwarding and the link's bytes, at f)
            // GCL13 (DESIGN.md 2.109): a store-and-forward packet also crosses its link once (one stream per link, no
            // hop forwarding): the link's bytes at f, which bind once the worker's loops are faster [H, FAB_LINK]
            const double tpe = mc ? pmax(tp * sc, spl * mc_link_us(pkt_b, f, ring->hdr_b))
                                  : pmax(tp * sc, (FAB_LINK_C0 + FAB_LINK_CPB * double(pkt_b)) / (f * 1e3));
            const bool lk = !mc && tpe > tp * sc;  // GCL13: the store-and-forward link binds
            // GCL12 (DESIGN.md 2.100): forwarding per K block (sk 0): every forwarded segment of a K block starts a
            // bubble after its upstream segment; an event of K block kb from segment seg waits kb (nss - 1) + seg
            // bubbles, the whole gather nkb (nss - 1)
            const std::optional<uint32_t> skv = sk < 0 ? std::nullopt : std::optional<uint32_t>(uint32_t(sk));
            const double bub = sk == 0 ? FWD_BUBBLE_US * sc : 0.0;
            uint32_t nfw = 1;  // forwarded segments per sub-block (the 4-die ring: 1)
            if (gm) {  // GCL: the slowest die's gates; the K loop runs n slices of nkb gather K blocks
                for (uint32_t r = 0; r < ring->n; ++r) {
                    const auto arr = gate_arrivals_gen(*ring, r, Ktl, kb, rows0, Mt, ring->L, mc, tpp_f, skv).arr;
                    const auto bt = block_table(*ring, r);
                    const uint32_t nss = std::max(worker_seg(*ring, r, 0).nss, worker_seg(*ring, r, 1).nss);
                    nfw = std::max(nfw, nss > 0 ? nss - 1 : 0u);
                    const size_t nfr = nss > 0 ? nss - 1 : 0;
                    for (size_t j = 0; j < arr.size(); ++j) {
                        const double nb =
                            bub > 0.0 && !bt.empty() ? double((j / bt.size()) * nfr + bt[j % bt.size()].seg) : 0.0;
                        const double v =
                            T0_US * sc + arr[j] * tpe + nb * bub - t0 * double(nkb + j) / double(ring->n * nkb);
                        stall = pmax(stall, v);
                    }
                }
            } else if (xm) {
                // GCL14 (DESIGN.md 2.109): mixed NoCs: each event at the later of its directions' counts, each direction
                // at its own packet time (the link law per direction)
                const double lkt = (FAB_LINK_C0 + FAB_LINK_CPB * double(pkt_b)) / (f * 1e3);
                const double te0 = pmax(tdx[0] * sc, lkt), te1 = pmax(tdx[1] * sc, lkt);
                const auto arr = gate_arrivals_x(Ktl, kb, rows0, 2, skv, tpp_f, fsx);
                for (size_t j = 0; j < arr.size(); ++j) {
                    const double nb = bub > 0.0 ? double(j / 3 + (j % 3 == 2 ? 1 : 0)) : 0.0;
                    const double v = T0_US * sc + pmax(arr[j][0] * te0, arr[j][1] * te1) + nb * bub -
                                     t0 * double(nkb + j) / double(4 * nkb);
                    stall = pmax(stall, v);
                }
            } else {
                const auto arr = gate_arrivals(Ktl, kb, ilv, rows0, 2, skv, tpp_f);
                for (size_t j = 0; j < arr.size(); ++j) {
                    // (ILV 2 events per K block: slice 1, slice 2 (own segments), slice 3 (forwarded))
                    const double nb = bub > 0.0 ? double(j / 3 + (j % 3 == 2 ? 1 : 0)) : 0.0;
                    // (GCL13: the link's time where it binds; else the loops' form, bit for bit as before)
                    const double v = (lk ? T0_US * sc + arr[j] * tpe : (T0_US + arr[j] * tp) * sc) + nb * bub -
                                     t0 * double(nkb + j) / double(4 * nkb);
                    stall = pmax(stall, v);
                }
            }
            double g = (gm || lk ? T0_US * sc + npk_f * tpe : (T0_US + npk_f * tp) * sc) + double(nkb * nfw) * bub;
            if (xm) {  // GCL14: the busier direction's whole sequence
                const double lkt = (FAB_LINK_C0 + FAB_LINK_CPB * double(pkt_b)) / (f * 1e3);
                const uint32_t sg = skv ? *skv : (int64_t(rows0) * kb / (int64_t(tpp_f) * 2) >= SEGK_MIN_PKTS ? 0u : 1u);
                const auto sq = xsplit_seq((ok && at == Mt && ends.size() <= 4) ? ends : std::vector<uint32_t>{Mt}, Ktl,
                                           sg == 1 ? 1u : nkb, 2, tpp_f, fsx);
                g = T0_US * sc + pmax(sq[0] * pmax(tdx[0] * sc, lkt), sq[1] * pmax(tdx[1] * sc, lkt)) +
                    double(nkb * nfw) * bub;
            }
            const double tot = pmax(t0 + stall, g) + (t_red - t0);
            // GCL3 (DESIGN.md 2.55): the TDP contour's clock at the matmul's busy core-cycles over the whole fused span
            // (a gather-bound call's matmul cores wait at their gates: the call's average activity, not the matmul's)
            return std::make_pair(tot, CallSt<FDet>{busy, tot, FDet{t_red, g, stall}});
        };
        const auto r = call_clock<FDet>(w, call);
        o.fused = r.T;
        o.amm_grid = r.state.det.t_red;
        o.gather = r.state.det.g;
        o.stall = r.state.det.stall;
        o.clk = r.f;
        o.tpp = tpp_f;
        o.plan = pl;
        o.mc = mc;
        o.segk = sk;
        o.kbw = kb;
    };
    // GCL7 (DESIGN.md 2.83) with GCL8 (DESIGN.md 2.80): each allowed gather (store-and-forward, then multicast) on each
    // candidate plan; the cheapest fused price (on a tie the earlier: store-and-forward first, then the candidates'
    // order). GCL8: on a Galaxy group a plan whose every gather placement shares routes is no fused plan (the M1 rule).
    // Each search whose plan is dropped under a gather (the orientation's matmul-cheapest, or its one-chunk plan) is
    // run again one column narrower (the free column takes the gather workers in distinct rows), with the narrower
    // plan's own one-chunk plan where that chunks, and priced the same way under each allowed gather (INT2 merge)
    struct Cand {
        const Plan2D* p;
        bool one;
    };
    // GCL13 (DESIGN.md 2.109): under kfree the head-ibw plans first (a tie keeps them); a plan equal to one already
    // listed is not priced twice. Their one-chunk plans are not searched (the full set's are)
    std::vector<Cand> cands;
    auto same = [](const Plan2D& x, const Plan2D& y) {
        if (x.t != y.t || x.chunks.size() != y.chunks.size()) {
            return false;
        }
        for (size_t i = 0; i < x.chunks.size(); ++i) {
            const auto &a1 = x.chunks[i].cfg, &b1 = y.chunks[i].cfg;
            if (a1.ibw != b1.ibw || a1.tr != b1.tr || a1.grid_x != b1.grid_x || a1.grid_y != b1.grid_y ||
                x.chunks[i].Mt != y.chunks[i].Mt || x.chunks[i].Nt != y.chunks[i].Nt) {
                return false;
            }
        }
        return true;
    };
    auto add_cand = [&](const std::optional<Plan2D>& p, bool one) {
        // GCL15 (DESIGN.md 2.114): an untransposed candidate whose in0 senders bind is not priced (tr_s above)
        const Plan2D* q = (p && !(tr_s && in0x(p))) ? &*p : nullptr;
        if (q != nullptr) {
            for (const auto& c : cands) {
                if (c.p != nullptr && same(*c.p, *q)) {
                    q = nullptr;
                    break;
                }
            }
        }
        cands.push_back({q, one});
    };
    // (CCL_TR=2 / the untransposed fallback moved p_tr into p_best above: the head-ibw plans follow the same moves)
    if (kfree && tr_ok && p_ht && debug::get_or("CCL_TR", "1") == "2") {
        p_hb = std::move(p_ht);
        p_ht.reset();
    }
    if (kfree && !p_hb) {
        p_hb = p_ht;
        p_ht.reset();
    }
    if (kfree) {
        add_cand(p_hb, false);
        add_cand(p_ht, false);
    }
    add_cand(p_best, false);
    add_cand(p_tr, false);
    add_cand(p_one, true);
    add_cand(p_one_t, true);
    std::vector<bool> mcs;
    for (const bool mc : {false, true}) {
        if (mc ? kinds.mc : kinds.sf) {
            mcs.push_back(mc);
        }
    }
    // GCL12 (DESIGN.md 2.100): on a 2D torus ring the store-and-forward gather's forwarding granularity is priced: per
    // chunk (the packet-count rule's choice below SEGK_MIN_PKTS) puts the forwarded slice behind the whole own slice,
    // which the full interleave's K order needs from its first K block (the matmul stalls at slice 3's first block);
    // per K block pays a bubble per forwarded segment. The cheaper fused price wins (the rule's on a tie). 298182
    // (l70_ff2, ring of 4, S 512 / 1024 bf16, 1024 bf8): per K block 82.0 / 130.0 / 116.1 vs per chunk 85.1 / 153.3 /
    // 121.2 us. Debug hook CCL_SEGK (the kernels' granularity forced) leaves the price at the rule's
    // GCL16 (DESIGN.md 2.117): also on a Galaxy's 1D ring of 4 (FABRIC_1D_RING: bubble flow control, X2's programs, the
    // same forwarding as the torus ring's). QB2's 1D ring keeps the 48-packet rule (its folded wrap links without bubble
    // flow control; the per-K-block bubble measured ~2 us there, §2.17). Debug hook CCL_SEG1D=0: torus only (A / B)
    const bool seg_g1 = ring != nullptr && ring->galaxy && !ring->f2d && ring4(*ring) && ring->bfc &&
                        debug::get_or("CCL_SEG1D", "1") != "0";
    const bool seg_priced =
        ring != nullptr && (ring->f2d || seg_g1) && ring->ring && ilv == 2 && !debug::get("CCL_SEGK");
    auto fused_best1 = [&](const Plan2D& pl, AgPrice& o, bool mc) {
        fused_of(pl, o, mc, -1);
        if (seg_priced && !mc && o.fused < INF) {
            AgPrice o2 = o;
            fused_of(pl, o2, mc, 0);
            if (o2.fused < o.fused) {
                o = o2;
            }
        }
    };
    // GCL13 (DESIGN.md 2.109): under kfree each gather K block width the plan's K blocks allow (an even divisor of Ktl
    // that every chunk's ibw divides), kbw first, then ascending; the cheapest fused price (the earlier on a tie)
    bool kfix = false;  // GCL15: set below (before any candidate is priced): ibw among the weight's own
    auto fused_best = [&](const Plan2D& pl, AgPrice& o, bool mc) {
        std::vector<uint32_t> ks;
        auto fits = [&](uint32_t k) {
            if (k % 2 || Ktl % k) {
                return false;
            }
            for (const auto& c : pl.chunks) {
                if (k % c.cfg.ibw) {
                    return false;
                }
            }
            return true;
        };
        // GCL15: under kfix only the plans of the weight's own ibws (each chunk's ibw divides kbw: the head's search)
        if (kfix && std::any_of(pl.chunks.begin(), pl.chunks.end(),
                                [&](const cost2d::Chunk& c) { return kbw % c.cfg.ibw != 0; })) {
            o.fused = INF;
            return;
        }
        if (!kfree || fits(kbw)) {
            ks.push_back(kbw);
        }
        if (kfree) {
            for (uint32_t k = 2; k <= Ktl; k += 2) {
                if (k != kbw && fits(k)) {
                    ks.push_back(k);
                }
            }
        }
        const AgPrice o0 = o;
        bool any = false;
        for (const uint32_t k : ks) {
            kb = k;
            AgPrice o1 = o0;
            fused_best1(pl, o1, mc);
            if (!any || o1.fused < o.fused) {
                o = o1;
            }
            any = true;
        }
        kb = kbw;
        if (!any) {
            o.fused = INF;
        }
    };
    // GCL15 (DESIGN.md 2.114): kbw_free frees the gather's K block; the matmul's K block (ibw) stays among the
    // weight's own (divisors of kbw: the head's search) where the call is matmul-bound: the head-ibw plan's gather
    // ends within its matmul's time (gather <= amm_grid). There the extra ibws only re-open the 2D planner's own close
    // calls. QB2 302916 zones / 302792 + 303072 fresh processes, q4_mlp_gu bf8 S 1024: ibw 8 (20 K blocks) priced
    // 335.67 vs ibw 10 (16) 335.76, measured 343.0 vs 339.1 us (S 2048 686.4 vs 675.2); the free gather K block itself
    // keeps its gains (bf8 q4_attn_qkv / gdn_in S 512 / 1024: 0.89-0.95 of the head). Hook CCL_KFIX=0: off (A / B)
    if (kfree && p_hb && debug::get_or("CCL_KFIX", "1") != "0") {
        AgPrice oh = out;
        kb = kbw;
        fused_best1(*p_hb, oh, kinds.sf ? false : kinds.mc);
        kfix = oh.fused < INF && oh.gather <= oh.amm_grid;
    }
    const AgPrice base = out;
    std::vector<Plan2DArgs> redo;
    bool first = true;
    for (const bool mc : mcs) {
        for (const auto& c : cands) {
            if (c.p == nullptr) {
                continue;
            }
            AgPrice o1 = base;
            fused_best(*c.p, o1, mc);
            if (first || o1.fused < out.fused) {
                out = o1;
            }
            first = false;
            if (!(o1.fused < INF)) {
                Plan2DArgs x = a;
                x.tr = c.p->chunks[0].cfg.tr;
                x.tr_only = x.tr;
                x.one_chunk = c.one;
                const bool dup = std::any_of(redo.begin(), redo.end(), [&](const Plan2DArgs& y) {
                    return y.tr == x.tr && y.one_chunk == x.one_chunk;
                });
                if (!dup) {
                    redo.push_back(x);
                }
            }
        }
    }
    if (rule && !redo.empty() && a.grid.first > 1) {
        for (auto& x : redo) {
            x.grid = {a.grid.first - 1, a.grid.second};
        }
        // (PLAN2: planned ahead above, or searched here)
        auto plans_of = [&](const std::vector<Plan2DArgs>& xs) {
            if (!redo_ahead) {
                return plan_2d_multi(w, epi, S, xs);
            }
            std::vector<std::optional<Plan2D>> r;
            for (const auto& x : xs) {
                r.push_back(ps[ahead_of(x)]);
            }
            return r;
        };
        auto pn = plans_of(redo);
        std::vector<Plan2DArgs> one;
        for (size_t i = 0; i < redo.size(); ++i) {
            if (pn[i] && !redo[i].one_chunk && pn[i]->chunks.size() > 1) {
                Plan2DArgs x = redo[i];
                x.one_chunk = true;
                one.push_back(x);
            }
        }
        for (auto& q : plans_of(one)) {
            pn.push_back(std::move(q));
        }
        for (const bool mc : mcs) {
            for (const auto& q : pn) {
                if (q) {
                    AgPrice o1 = base;
                    fused_best(*q, o1, mc);
                    if (o1.fused < out.fused) {
                        out = o1;
                    }
                }
            }
        }
    }
    return out;
}

std::string choose_ag(const AgPrice& p) { return p.fused <= p.split ? "fused" : "split"; }

RsPrice price_rs(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo* ring, const cost::Geometry& geo,
    std::optional<double> t_pkt, std::optional<double> f_opt) {
    const auto epi = ccl_epi(std::nullopt);
    const uint32_t Nbt = Nb / 32;
    const int64_t nph = ring != nullptr ? ring->n : N;  // GCL: phases = the ring's dies (QB2: 4)
    Plan2DArgs a;
    a.grid = mm_grid(ring);
    a.ibws = divisors(w.Kt);
    a.ocb = 4096;
    a.min_blocks = RS1_MIN_BLOCKS;
    a.rem = false;
    a.Nt = Nbt;
    RsPrice out;
    if ((Nbt / 2) % 2) {  // GCL: the RS workers move tile pairs of each half block (Nb / 32 / 2 even; QB2's always are)
        return out;
    }
    const auto p = plan_2d(w, epi, S, a);
    if (!p) {
        return out;
    }
    std::vector<double> tps;
    for (const auto& c : p->chunks) {
        double tp = 0;
        if (t_pkt) {
            tp = *t_pkt;
        } else if (ring == nullptr) {
            tp = T_PKT_US;
        } else {
            tp = choose_workers(*ring, geo, {c.cfg.grid_x, c.cfg.grid_y}, ring->L, LoopCosts::rs1()).t_pair;
        }
        tps.push_back(tp);
    }
    auto call = [&](double f) {
        const double sc = F_LOOP_GHZ / f;
        double tot = 0.0, busy = 0.0, mm = 0.0, t_x = 0.0;
        RsPrice d;
        for (size_t i = 0; i < p->chunks.size(); ++i) {
            const auto& c = p->chunks[i];
            const double tp = tps[i];
            const auto at = chunk_at(w, epi, c, f);
            const double fill = at.fill, tail = at.tail;
            const double t_ph = pmax(at.t_us - fill - tail, 0.0);
            const int64_t nb = std::max<int64_t>(w.Kt / c.cfg.ibw, 1);
            const bool stash = stash_fits(c, w);
            const auto [rw0, rw1] = rs_phase_rw(w, Nb, c.Mt, stash);
            const double d0 = dram_us(double(rw0.first), double(rw0.second), f);
            const double d1 = dram_us(double(rw1.first), double(rw1.second), f);
            const double part = double(uint64_t(c.Mt) * Nbt * 2048);
            const double r_rd = dram_us(part, 0, f);
            const int64_t npk = cdiv(int64_t(c.Mt) * (Nbt / 2) / 2, 2);
            t_x = (T0_US + double(npk) * tp) * sc;
            double e = fill + pmax(t_ph, d0);
            const double t_wr = dram_us(0, part, f);
            for (int k = 1; k < nph; ++k) {
                const double w_prev = e + pmax(tail, t_wr);
                e = pmax(e + pmax(t_ph + r_rd, d1), w_prev + t_x + r_rd + t_ph / double(nb));
            }
            tot += e + tail;
            mm += fill + pmax(t_ph, d0) + double(nph - 1) * pmax(t_ph + r_rd, d1) + tail;
            busy += double(nph) * at.busy + rs_busy(w, c.Mt, Nbt, stash, 3 * (nph - 1), nph - 1, nph - 1);
            d.phases.push_back(RsPhase{cost::py_round(t_ph, 2), cost::py_round(d0, 2), cost::py_round(d1, 2),
                                       cost::py_round(r_rd, 2), stash});
        }
        d.xfer = t_x;
        d.mm = mm;
        return std::make_pair(tot, CallSt<RsPrice>{busy, CLK_WINDOW_MATMUL ? mm : tot, d});
    };
    if (!f_opt) {
        auto r = call_clock<RsPrice>(w, call);
        out = r.state.det;
        out.fused = r.T;
        out.clk = r.f;
    } else {
        auto r = call(*f_opt);
        out = r.second.det;
        out.fused = r.first;
        out.clk = *f_opt;
    }
    out.step = p->t;
    return out;
}

RsdPrice price_rsd(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo* ring, const cost::Geometry& geo,
    std::optional<double> t_pkt, std::optional<double> t_loc_, std::optional<double> f_opt, int noc) {
    RsdPrice out;
    const auto epi = ccl_epi(std::nullopt);
    const uint32_t Nbt = Nb / 32;
    if (Nbt % 8) {
        return out;
    }
    const int64_t nst = ring != nullptr ? ring->n : N;  // GCL: stages = the ring's dies (QB2: 4)
    Plan2DArgs a;
    a.grid = mm_grid(ring);
    a.ibws = divisors(w.Kt);
    a.Nt = Nbt;
    a.m_mult = rsd_mult(Nbt);
    const auto p = plan_2d(w, epi, S, a);
    if (!p) {
        return out;
    }
    const double t_loc = t_loc_.value_or(T_LOC_US);
    const uint32_t L = ring != nullptr ? ring->L : 2;
    for (const auto& c : p->chunks) {
        if ((uint64_t(c.Mt) * Nbt) % 16 || c.nt0) {
            return RsdPrice{};
        }
    }
    struct Cand {
        std::optional<std::string> place;
        int noc;
        double tp0;
    };
    std::vector<std::vector<Cand>> cands;
    for (const auto& c : p->chunks) {
        if (t_pkt || ring == nullptr) {
            cands.push_back({Cand{std::nullopt, noc, t_pkt.value_or(T_PKT_US)}});
            continue;
        }
        // HANG2 (DESIGN.md 2.108): the free row with NoC0 senders is no longer excluded. Its X9-4 stall was the response-VC
        // lock of the pre-KRN kernels (acked DRAM writes next to long read replies; Galaxy 299554 reproduced it only with
        // CCL_ACKED + CCL_RD1), which posted writes + fence and NoC1 reads <= 1 KiB remove; it is priced like the others
        const auto tab = choose_workers(*ring, geo, {c.cfg.grid_x, c.cfg.grid_y}, L, LoopCosts{}).table;
        const auto fp = debug::get("XRD_PLACE"), fn = debug::get("XRD_NOC");
        std::vector<Cand> ok;
        for (const auto& e : tab) {
            if ((!fp || e.place == *fp) && (!fn || e.noc == std::stoi(*fn))) {
                ok.push_back(Cand{e.place, e.noc, e.t_pair});
            }
        }
        if (ok.empty()) {
            for (const auto& e : tab) {
                ok.push_back(Cand{e.place, e.noc, e.t_pair});
            }
        }
        cands.push_back(ok);
    }
    const bool fin = debug::get_or("XRD_FIN", "1") == "1";  // finisher cores (debug hook XRD_FIN=0: off)
    struct Ch {
        double t = 0, mm = 0, busy = 0;
        RsdStage st;
    };
    auto chunk = [&](const cost2d::Chunk& c, double tp0, bool rd_noc1, double f, const ChunkAt& at) {
        const double sc = F_LOOP_GHZ / f;
        const double tp = tp0 * sc, tl = t_loc * sc;
        const double fill = at.fill, tail = at.tail;
        const bool stash = stash_fits(c, w);
        const auto rw1 = rs_phase_rw(w, Nb, c.Mt, stash).second;
        const double t_ph = pmax(pmax(at.t_us - fill - tail, dram_us(double(rw1.first), double(rw1.second), f)), 0.0);
        const int64_t npk = int64_t(c.Mt) * Nbt / 16 * (4 / L);
        const double part = double(uint64_t(c.Mt) * Nbt * 2048);
        const double t_wr = dram_us(0, part, f);
        const double t_turn = rd_noc1 ? dram_us(part, 0, f) : 0.0;
        double end = 0.0, door = 0.0;
        for (int k = 0; k < nst; ++k) {
            const double w0 = fill + double(k + 1) * t_ph + pmax(tail - t_wr, 0.0);
            const double ov = k ? std::min(pmax(end - w0, 0.0), t_wr) : 0.0;
            const double dk = t_wr != 0.0 ? t_turn * ov / t_wr : 0.0;
            door = pmax(door, dk);
            const double e_k = w0 + t_wr + dk;
            if (k == nst - 1 && fin) {
                end = pmax(e_k + double(npk) * tl, end + 4 * tp);
            } else {
                end = pmax(e_k, end) + double(npk) * (k < nst - 1 ? tp : pmax(tl, tp));
            }
        }
        Ch r;
        r.t = T0_US * sc + end;
        r.mm = fill + double(nst) * t_ph + tail;
        r.busy = double(nst) * at.busy + rs_busy(w, c.Mt, Nbt, stash, 3 * nst - 1, nst - 1, nst - 1);
        r.st = RsdStage{cost::py_round(t_ph, 2), cost::py_round(tp, 4), cost::py_round(end, 2), cost::py_round(door, 2),
                        uint32_t(npk)};
        return r;
    };
    auto call = [&](double f) {
        double tot = 0.0, mm = 0.0, busy = 0.0;
        RsdPrice d;
        for (size_t i = 0; i < p->chunks.size(); ++i) {
            const auto& c = p->chunks[i];
            const auto at = chunk_at(w, epi, c, f);
            std::optional<Ch> best;
            const Cand* bc = nullptr;
            auto key = [](const Ch& r, const Cand& k) {
                return std::make_tuple(cost::py_round(r.t, 6), k.tp0, !(k.place && *k.place == "row"), k.noc != 1);
            };
            for (const auto& k : cands[i]) {
                const Ch r = chunk(c, k.tp0, k.noc == 0, f, at);
                if (!best || key(r, k) < key(*best, *bc)) {
                    best = r;
                    bc = &k;
                }
            }
            tot += best->t;
            mm += best->mm;
            busy += best->busy;
            d.stages.push_back(best->st);
            d.picks.emplace_back(bc->place, bc->noc);
        }
        d.mm = mm;
        return std::make_pair(tot, CallSt<RsdPrice>{busy, CLK_WINDOW_MATMUL ? mm : tot, d});
    };
    if (!f_opt) {
        auto r = call_clock<RsdPrice>(w, call);
        out = r.state.det;
        out.fused = r.T;
        out.clk = r.f;
    } else {
        auto r = call(*f_opt);
        out = r.second.det;
        out.fused = r.first;
        out.clk = *f_opt;
    }
    out.planned = true;
    return out;
}

std::optional<double> tt_rs_us_glx(uint32_t S, uint32_t N, uint32_t n, bool ring) {
    // (bytes per die S N 2, us) per (n, ring): tt_rs_probe.py on TTOP bh-glx-120-d01u08 (75 W), FABRIC_1D_RING / FABRIC_1D,
    // N 3584 / 4096 / 5120 x S 32-4096 (running maximum: non-decreasing in the bytes); fp_model/gcl/res/rsprobe
    static const std::map<std::pair<uint32_t, bool>, std::vector<std::pair<double, double>>> TAB =
    {{{4, false}, {{229376, 23.96}, {262144, 24.32}, {327680, 28.76}, {917504, 37.58}, {1048576, 38.09}, {1310720, 43.35}, {3670016, 89.67}, {4194304, 99.59}, {5242880, 119.79}, {7340032, 164.05}, {8388608, 185.00}, {10485760, 224.04}, {14680064, 291.82}, {16777216, 331.27}, {20971520, 399.62}, {29360128, 536.16}, {33554432, 618.06}, {41943040, 754.47}}},
     {{4, true}, {{229376, 12.16}, {262144, 12.20}, {327680, 13.60}, {917504, 19.04}, {1048576, 19.54}, {1310720, 21.82}, {3670016, 45.42}, {4194304, 52.12}, {5242880, 62.24}, {7340032, 84.73}, {8388608, 106.86}, {10485760, 117.34}, {14680064, 161.98}, {16777216, 201.69}, {20971520, 227.31}, {29360128, 295.66}, {33554432, 366.45}, {41943040, 450.48}}},
     {{8, false}, {{229376, 36.57}, {262144, 36.68}, {327680, 37.40}, {917504, 47.98}, {1048576, 48.10}, {1310720, 57.01}, {3670016, 98.44}, {4194304, 110.90}, {5242880, 132.83}, {7340032, 176.34}, {8388608, 200.18}, {10485760, 242.14}, {14680064, 330.72}, {16777216, 374.07}, {20971520, 463.37}, {29360128, 625.89}, {33554432, 703.48}, {41943040, 873.39}}},
     {{8, true}, {{229376, 16.96}, {262144, 17.74}, {327680, 18.03}, {917504, 23.02}, {1048576, 23.75}, {1310720, 26.85}, {3670016, 46.98}, {4194304, 52.55}, {5242880, 63.54}, {7340032, 85.82}, {8388608, 97.79}, {10485760, 120.21}, {14680064, 165.37}, {16777216, 205.12}, {20971520, 233.12}, {29360128, 323.77}, {33554432, 388.94}, {41943040, 459.71}}}};
    const auto it = TAB.find({n, ring});
    if (it == TAB.end() || it->second.empty()) {
        return std::nullopt;
    }
    const auto& t = it->second;
    const double b = double(S) * double(N) * 2.0;
    if (b <= t.front().first) {
        return t.front().second;
    }
    for (size_t i = 0; i + 1 < t.size(); ++i) {
        if (b <= t[i + 1].first) {
            return t[i].second + (t[i + 1].second - t[i].second) * (b - t[i].first) / (t[i + 1].first - t[i].first);
        }
    }
    return t.back().second * b / t.back().first;
}

SplitPrice split_price(const WeightLayout& w, uint32_t S, const AmmPlan& amm, const RingGeo* ring) {
    const auto pl = amm(S);
    std::optional<double> glx;
    if (ring != nullptr && ring->galaxy) {
        glx = tt_rs_us_glx(S, w.N, ring->n, ring->ring);
    }
    const double rs = glx ? *glx : tt_rs_us(S);
    SplitPrice out;
    if (pl.mode != "2D" || pl.chunks.empty()) {
        out.split = pl.t_us + rs;  // split_us(t, S) = t + tt_rs_us(S) on QB2
        out.amm = pl.t_us;
        return out;
    }
    const auto epi = ccl_epi(std::nullopt);
    struct D {
        double amm = 0;
    };
    auto call = [&](double f) {
        double t = 0.0, b = 0.0;
        for (const auto& c : pl.chunks) {
            const auto at = chunk_at(w, epi, c, f);
            t += at.t_us;
            b += at.busy;
        }
        return std::make_pair(t + rs, CallSt<D>{b, t, D{t}});  // CLK_WINDOW "matmul"
    };
    auto r = call_clock<D>(w, call);
    out.split = r.T;
    out.clk = r.f;
    out.amm = r.state.det.amm;
    return out;
}

bool rs_gen_ok(const RingGeo& g) { return g.ring; }  // GCL: the n-phase FusedRS1 / FusedRSD run on any ring

std::vector<std::pair<std::string, double>> rs_prices(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo,
    const AmmPlan& amm) {
    double t_split = INF;
    try {
        t_split = split_price(w, S, amm, &ring).split;
    } catch (const std::exception&) {
        t_split = INF;
    }
    if (gen(ring) && !rs_gen_ok(ring)) {  // GCL: the fused RS schedules are ring steps (a line: split only)
        return {{"split", t_split}, {"fused", INF}, {"decoupled", INF}};
    }
    std::vector<std::pair<std::string, double>> out{{"split", t_split}, {"fused", price_rs(w, Nb, S, &ring, geo).fused}};
    double dec = INF;
    try {
        if ((Nb / 32) % 8 == 0 && ring.L == 2) {
            dec = price_rsd(w, Nb, S, &ring, geo).fused;
        }
    } catch (const std::exception&) {
        dec = INF;
    }
    out.emplace_back("decoupled", dec);
    return out;
}

std::string choose_rs(const std::vector<std::pair<std::string, double>>& prices) {
    size_t best = 0;
    for (size_t i = 1; i < prices.size(); ++i) {
        if (prices[i].second < prices[best].second) {
            best = i;
        }
    }
    return prices[best].first;
}

// ------------------------------------------------------------------------------------------------ RS geometry
uint32_t rsd_mult(uint32_t Nbt) { return 16 / std::gcd(Nbt, 16u); }

std::pair<uint32_t, uint32_t> step_blocks(uint32_t r, uint32_t k, uint32_t n) {
    if (n != N) {  // GCL: the general ring (n = 4 keeps X2's table below; the same blocks)
        return {(r + n - k % n) % n, (r + k) % n};
    }
    switch (k) {
        case 1: return {(r + N - 1) % N, (r + 1) % N};
        case 2: return {(r + 2) % N, (r + 2) % N};
        case 3: return {(r + 1) % N, (r + N - 1) % N};
        default: return {r, r};
    }
}

std::vector<std::pair<uint32_t, uint32_t>> step_runs(
    uint32_t r, uint32_t k, uint32_t Nbt, uint32_t nt0, std::optional<uint32_t> Nt_, uint32_t n) {
    const auto [a, b] = step_blocks(r, k, n);
    const uint32_t h = Nbt / 2;
    const std::array<std::pair<uint32_t, uint32_t>, 2> full{{{a * Nbt, h}, {b * Nbt + h, h}}};
    const uint32_t Nt = Nt_.value_or(Nbt - nt0);
    std::vector<std::pair<uint32_t, uint32_t>> out;
    uint32_t at = 0;
    for (const auto& [r0, wd] : full) {
        const uint32_t lo = std::max(nt0, at), hi = std::min(nt0 + Nt, at + wd);
        if (lo < hi) {
            out.emplace_back(r0 + lo - at, hi - lo);
        }
        at += wd;
    }
    return out;
}

std::vector<std::pair<uint32_t, uint32_t>> rsd_runs(uint32_t r, uint32_t k, uint32_t Nbt, uint32_t n) {
    const auto [a, b] = step_blocks(r, k, n);
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (uint32_t c = 0; c < Nbt; c += 4) {
        const uint32_t blk = c % 8 < 4 ? a : b;
        const uint32_t t0 = blk * Nbt + c;
        if (!out.empty() && out.back().first + out.back().second == t0) {
            out.back().second += 4;
        } else {
            out.emplace_back(t0, 4);
        }
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::ccl
