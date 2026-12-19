// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _cost_bands.rows_estimate (the ROWS model) at the default switches: ROWS_NOC on (the page latencies from
// noc::lat_read, DESIGN §2.18 N4), WDIST_RD on (wdist_cycles, QKV; FIT2b: one form, receiver law), ROWS_L1_AGG off (QKV); act_ra() = 1.
//
// ROWS (DESIGN §2.6; §2.18 N4, L1, QKV): every core reads its own activation rows (astream_out, NoC0; the top n1_rows
// NoC rows on NoC1) and computes rows x N against a resident weight that one wdist sender per grid rectangle reads and
// multicasts once. Estimate at AICLK f, in us: a core's activation ends at the first-page latency + max(its page issue,
// its busiest link's bytes at 64 B/clk, the all-core channel cap: the channels' page rate or the doors' ejection, FIT2b); the weight at max over rectangles of
// wdist's first response + its multicast (per block reads + multicast, wdist_cycles). A core computes after both (only
// the last K block's compute is after the data: kb / Kt of it, an overlap assumption); a spill core (rows x N > 8
// tiles) also waits for its first KCB window behind the start-up burst (processor sharing at the aggregate rate, DESIGN
// §2.18 L1). Output: each core's write issue, or the DRAM output at 8 x CH_GBPS after the first core (the read channel
// rate; an assumption, CONSTANTS_REGISTER), + the write barrier; T = ROWS_FIXED_US + end (the old fitted fixed term,
// cost_bands_internal.hpp). The clock: clk::solve_clock on the activity (busy cycles x in0_k + k_dram_b / DRAM byte +
// k_noc_b / NoC byte; CAL2, DESIGN §2.72) / T, tolerance 1e-3 GHz (DESIGN §1.8). Closed form: maxima and sums over cores and rectangles.

#include "cost_bands.hpp"
#include "cost_bands_internal.hpp"

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <set>

#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "../rows/rows_program.hpp"
#include "clock.hpp"
#include "cost2d.hpp"  // rm_tail_cycles (NAT17)

namespace ttnn::experimental::prim::automatmul::cost {

// (QKV) ROWS weight distribution per grid rectangle, in cycles after the first strip row's response (_cost_bands.wdist_cycles)
// Per block: ns x kb strip-row reads at C_WDIST_RD_L1 (wdist's own read loop, measured in situ: QKV 238958; N4 probe P9
// alone 47 per request) + the block's linked multicast with its data phase stretched by the receiver law. FIT2b (DESIGN.md
// 2.48): the receiver law of N6-N8 (probes P5f-P5i: a multicast whose receiver reads or serves a read-response flow on a
// link shared with another flow lands at 1 + 0.5 f of its data time, f the share of the multicast's time during which
// such a packet interleaves; 1.43-1.53 at full overlap, single uncontended flows 1.00) replaces MC_RECV_SLOW 1.2 (a
// fitted ratio, MEAS_dm s4); f_rx is the caller's: the busiest receiver's activation landing rate over the port's
// 64 B/clk (the share of time its response packets stream). DRAM input takes the same form in place of C_WDIST_RD 95 (an
// in-situ composite that held the multicast too, QKV-3: the multicast is now priced once).
double wdist_cycles(int64_t ns, int64_t kb, int64_t NB, double blk_b, int64_t D, double Hh, double f_rx) {
    const int64_t npk = std::max<int64_t>(1, (int64_t(blk_b) + C::PKT - 1) / C::PKT);
    const double mc = (1.0 + 0.5 * std::clamp(f_rx, 0.0, 1.0)) * blk_b / 64.0 + C::MC_FIX + C::MC_HOP * Hh +
                      double(npk - 1) * (C::MC_LINK_FIX + C::MC_LINK_DEST * double(D)) + 1 + C::MC_LINK_FIX +
                      C::MC_LINK_DEST * double(D);
    return double(NB) * (double(ns * kb) * C::C_WDIST_RD_L1 + mc);
}

namespace {
// astream_out's read-ahead in ROWS: one chunk (ROWS passes its own ACT_RA, DESIGN §2.18 R1; QKV measured with 1). A
// constant here: no hook is read in C++.
constexpr uint32_t ACT_RA = 1;  // _rowsmode.act_ra() (debug hook ROWS_RA unset)
using RLink = std::tuple<XY, XY, int>;
}  // namespace

std::optional<std::pair<double, RowsDetail>> rows_estimate(
    const WeightLayout& w, const CostEpi& epi, uint32_t M, bool in_l1, bool out_l1, std::optional<uint32_t> cb_room,
    uint32_t n1_rows) {
    const Geometry& die = geometry_ref(w);
    Epilogue e;
    e.act = epi.act;
    e.odt = epi.odt;
    e.idt = epi.idt;
    e.bias = epi.bias;  // NAT5: ROWS fuses a row bias (its CBs count in the shape's L1)
    e.bdt = epi.bdt;
    e.rm = epi.rm;  // NAT17: the row-major CB in the shape's L1
    const auto sh = rows::shape(w, e, M, cb_room);
    // NAT5: the fused bias (not with SwiGLU): wdist's sender reads its Nt tiles after the weight and multicasts them as
    // one more block; every core adds it to its partials after all of K (compute.cpp bias_copy_out)
    const bool fbias = epi.bias && !hw::is_pair(epi.act);
    const int64_t bias_tb = hw::dt_tile_bytes(epi.bdt, 32);
    if (!sh) {
        return std::nullopt;
    }
    const auto& co = w.co;
    std::vector<Core> cores;
    for (uint32_t y = 0; y < w.gy; ++y) {
        for (uint32_t x = 0; x < w.gx; ++x) {
            cores.emplace_back(x, y);
        }
    }
    std::set<uint32_t> nxs, nys;
    for (const auto& cc : cores) {
        nxs.insert(co.at(cc)[0]);
        nys.insert(co.at(cc)[1]);
    }
    const std::vector<uint32_t> nx(nxs.begin(), nxs.end()), ny(nys.begin(), nys.end());
    std::set<uint32_t> east(nx.size() >= 2 ? nx.end() - 2 : nx.begin(), nx.end());
    std::vector<Core> order = cores;
    std::stable_sort(order.begin(), order.end(), [&](const Core& a, const Core& b) {
        const auto ka = std::make_tuple(!east.contains(co.at(a)[0]), -int(co.at(a)[1]), -int(co.at(a)[0]));
        const auto kb = std::make_tuple(!east.contains(co.at(b)[0]), -int(co.at(b)[1]), -int(co.at(b)[0]));
        return ka < kb;
    });
    std::set<Core> extra(order.begin(), order.begin() + std::min<size_t>(sh->r, order.size()));
    std::map<Core, int64_t> rows;
    for (const auto& cc : cores) {
        rows[cc] = sh->q + (extra.contains(cc) ? 1 : 0);
    }
    std::set<uint32_t> topy(ny.begin(), ny.begin() + std::min<size_t>(n1_rows, ny.size()));
    std::set<Core> top;
    for (const auto& cc : cores) {
        if (topy.contains(co.at(cc)[1])) {
            top.insert(cc);
        }
    }
    const int64_t Kt = w.Kt, Nt = w.Nt, kb = sh->kb, NB = sh->NB;
    const int64_t page = hw::dt_tile_bytes(epi.idt, 32);  // activation bytes per page (NAT: the input's dtype)
    std::map<RLink, double> load;
    std::map<Core, std::set<RLink>> routes;
    std::vector<XY> srcs;
    if (in_l1) {
        for (const auto& s : cores) {
            srcs.push_back(die.ph(s));
        }
    } else {
        for (const auto& [x, y] : bands::EP_NOC0) {
            srcs.push_back({x, y});
        }
    }
    for (const auto& cc : cores) {
        const int64_t nbytes = rows[cc] * Kt * page;
        const XY dst = die.ph(cc);
        std::set<RLink> rl;
        for (const auto& src : srcs) {
            const bool t1 = top.contains(cc);
            const auto links = t1 ? Geometry::path1(src, dst) : Geometry::path0(src, dst);
            for (const auto& [a, b] : links) {
                const RLink l{a, b, t1 ? 1 : 0};
                load[l] = load[l] + double(nbytes) / double(srcs.size());
                rl.insert(l);
            }
        }
        routes[cc] = std::move(rl);
    }
    const auto rects = rows::grid_rects(w);
    const int64_t wb = Kt * Nt * w.tb;
    double lat_cyc;
    std::map<Core, double> wlat_cyc;
    {  // ROWS_NOC
        const double cpg = in_l1 ? C::C_PG_ISSUE_L1 : C::C_PG_ISSUE_DRAM;
        std::vector<XY> l1_srcs;
        // L1 input's first-page latency: the mean lone read over every 7th core as sources (a sample, as the Python's
        // cores[::7]; the stride has no recorded reason)
        for (size_t i = 0; i < cores.size(); i += 7) {
            l1_srcs.push_back(die.ph(cores[i]));
        }
        double accs = 0;
        for (const auto& cc : cores) {
            const int noc = top.contains(cc) ? 1 : 0;
            const XY dst = die.ph(cc);
            double s = 0;
            size_t n = 0;
            if (in_l1) {
                for (const auto& t : l1_srcs) {
                    s += noc::lat_read(noc, dst, t, page, false, cpg);
                    ++n;
                }
            } else {
                for (const auto& t : (noc ? noc::EP_NOC1 : noc::EP_NOC0)) {
                    s += noc::lat_read(noc, dst, t, page, true, cpg);
                    ++n;
                }
            }
            accs += s / double(n);
        }
        lat_cyc = accs / double(cores.size());
        int64_t nsr = 0;
        for (const auto& st : w.live()) {
            nsr += st.w > 0 ? 1 : 0;
        }
        nsr = std::max<int64_t>(1, nsr);
        // wdist's request: one strip row of a block (weight bytes / (blocks x strips x kb)), at least 64 B
        const int64_t rq = std::max<int64_t>(64, wb / std::max<int64_t>(1, NB * nsr * kb));
        for (const auto& r : rects) {
            const XY sd = die.ph(r.cores.back());
            double s = 0;
            for (const auto& d : noc::EP_NOC1) {
                // 36.0: the issue cycles passed for wdist's first read. PROVENANCE UNKNOWN (no comment in the Python;
                // it equals noc::c_iss("in0_tt")).
                s += noc::lat_read(1, sd, d, double(rq), true, 36.0);
            }
            wlat_cyc[r.cores.back()] = s / 8;
        }
    }
    int64_t tot_act = 0;
    for (const auto& cc : cores) {
        tot_act += rows[cc] * Kt * page;
    }
    // FAB: the wdist sender of the NoC0-activation part reads its strip rows on NoC1: under the fabric bit each row
    // (rq bytes) in <= 1 KiB commands, each further piece its plain issue, per block ns x kb rows
    double w_x = 0.0;
    if (rd1_split() && top.size() < cores.size() && rd1_ws() >= 0.0) {
        int64_t nsr = 0;
        for (const auto& st : w.live()) {
            nsr += st.w > 0 ? 1 : 0;
        }
        const int64_t rq = std::max<int64_t>(64, wb / std::max<int64_t>(1, NB * std::max<int64_t>(1, nsr) * kb));
        w_x = double(NB * std::max<int64_t>(1, nsr) * kb) * (double(rd1_pieces(double(rq))) - 1.0) * rd1_ws();
    }
    int64_t ns = 0;
    for (const auto& st : w.live()) {
        ns += st.w > 0 ? 1 : 0;
    }
    const auto run = [&](double f) {
        const double fk = f * 1e3;
        auto us = [&](double cyc) { return cyc / fk; };
        std::map<RLink, double> link_us;
        for (const auto& [l, v] : load) {
            link_us[l] = v / (C::EP_B_PER_CLK * fk);
        }
        // FIT2b (DESIGN.md 2.48): the eight channels at their rate for one activation page (the bytes at CH_GBPS plus
        // the channel's per-request occupancy REQ_A_RD, MEAS_dm s10.6), or the eight doors' ejection (64 B / clk each),
        // the lower, in place of ROWS_DRAM_GBPS 365 (probe_row.py's aggregate, link sharing in it: each core's busiest
        // link is t_link below)
        const double pg_c = double(page) / (C::CH_GBPS / f);
        const double agg = std::min(8 * C::CH_GBPS * pg_c / (pg_c + C::REQ_A_RD), 8 * C::EP_B_PER_CLK * f) * 1e3;
        // all-core channel bound: activation + twice the weight bytes at agg. The factor
        // 2 on the weight: PROVENANCE UNKNOWN (CONSTANTS_REGISTER: unexplained, likely the two wdist senders each
        // reading the whole weight, DESIGN §2.6).
        const double t_ch = double(tot_act + wb * 2) / agg;
        const double t_ch_l1 = C::ROWS_L1_AGG ? double(tot_act) / agg : 0.0;  // QKV: off
        const double lat = us(lat_cyc);
        std::map<Core, double> act_end;
        std::vector<double> act_vals;
        for (const auto& cc : cores) {
            // FAB (DESIGN.md 2.41 item 4): under the fabric bit a NoC1 core's DRAM pages in <= 1 KiB commands, each
            // further piece its plain issue (RD1_WS_PLAIN)
            const double x_iss = (rd1_split() && !in_l1 && top.contains(cc) && rd1_ws() >= 0.0)
                                     ? double(rows[cc] * Kt) * (double(rd1_pieces(double(page))) - 1.0) * rd1_ws() : 0.0;
            const double t_issue = us(double(rows[cc] * Kt) * (in_l1 ? C::C_PG_ISSUE_L1 : C::C_PG_ISSUE_DRAM) +
                                      double(rows[cc] * NB) * C::C_ROW_ISSUE + x_iss);
            double t_link = 0;
            bool first = true;
            for (const auto& l : routes[cc]) {
                t_link = first ? link_us.at(l) : std::max(t_link, link_us.at(l));
                first = false;
            }
            // a core's activation: first page + the slowest of its page issue (C_PG_ISSUE per page + C_ROW_ISSUE per
            // row and block, N4), its busiest link (fair share at 64 B/clk) and the channel cap
            act_end[cc] = lat + std::max({t_issue, t_link, in_l1 ? t_ch_l1 : t_ch});
            act_vals.push_back(act_end[cc]);
        }
        double t_w = 0.0;
        // FIT2b: the receiver law's f: a ROWS core's activation landing rate (its pages over its activation time) over
        // its NIU port's EP_B_PER_CLK, the busiest receiver of the rectangle
        auto f_rx = [&](const auto& r) {
            double fm = 0.0;
            for (const auto& cc : r.cores) {
                auto it = act_end.find(cc);
                if (it != act_end.end() && it->second > lat) {
                    fm = std::max(fm, double(rows[cc] * Kt * page) / ((it->second - lat) * fk) / C::EP_B_PER_CLK);
                }
            }
            return fm;
        };
        for (const auto& r : rects) {
            const XY a = die.ph(r.cores.back()), b = die.ph(r.cores.front());
            const double span = std::abs((a.first - b.first) + (a.second - b.second));
            const int64_t n = std::max<int64_t>(1, (wb + C::PKT - 1) / C::PKT);
            const double wl = us(wlat_cyc.at(r.cores.back()));
            // the weight multicast alone: flits + per packet MC_FIX + MC_HOP span, + per block the count word (one flit
            // + MC_FIX + MC_HOP span), unlinked (NOC-19)
            t_w = std::max(t_w, wl + us(double(wb) / 64.0 + n * (C::MC_FIX + C::MC_HOP * span) +
                                        NB * (1 + C::MC_FIX + C::MC_HOP * span)));
            // WDIST_RD (QKV: wdist_cycles; L1 input: C_WDIST_RD_L1 reads + the linked multicast)
            t_w = std::max(t_w, wl + us(wdist_cycles(ns, kb, NB, double(wb) / double(NB),
                                                     int64_t(r.cores.size()) - 1, span, f_rx(r)) + w_x));
        }
        // NAT5: the bias block after the weight (wdist.cpp AMM_BIAS): Nt page reads (the first response's latency + a
        // page issue each, as the activation pages; FAB: <= 1 KiB pieces under the fabric bit), then its multicast (the
        // flits + MC_FIX + MC_HOP span per packet) and the count word (one flit + MC_FIX + MC_HOP span)
        double t_wb = t_w;
        if (fbias) {
            const double bx = (rd1_split() && rd1_ws() >= 0.0)
                                  ? double(Nt) * (double(rd1_pieces(double(bias_tb))) - 1.0) * rd1_ws() : 0.0;
            for (const auto& r : rects) {
                const XY a = die.ph(r.cores.back()), b = die.ph(r.cores.front());
                const double span = std::abs((a.first - b.first) + (a.second - b.second));
                const double bb = double(Nt * bias_tb);
                const int64_t np = std::max<int64_t>(1, (int64_t(bb) + C::PKT - 1) / C::PKT);
                t_wb = std::max(t_wb, t_w + us(wlat_cyc.at(r.cores.back()) + double(Nt) * C::C_PG_ISSUE_DRAM + bx +
                                               bb / 64.0 + double(np) * (C::MC_FIX + C::MC_HOP * span) + 1 +
                                               C::MC_FIX + C::MC_HOP * span));
            }
        }
        const double agg_b = agg;
        std::map<Core, int64_t> burst, tot_b;
        int64_t sburst = 0;
        for (const auto& cc : cores) {
            burst[cc] = std::min<int64_t>(ACT_RA, NB) * rows[cc] * kb * page;
            tot_b[cc] = rows[cc] * Kt * page;
            sburst += burst[cc];
        }
        // wdist's first KCB window: behind the start-up burst at the aggregate rate, then KCB blocks at its block
        // period (DESIGN §2.18 L1)
        const double w_first = std::min(t_w, double(sburst) / agg_b + t_w / double(NB) * double(sh->KCB));
        double busy = 0.0;
        std::vector<std::pair<Core, double>> ends;
        double tot_out = 0;
        // NAT20 (DESIGN.md 2.82 "Price"): a row-major output: each core's row writer end and the row writes' door time
        std::map<Core, double> rm_wend;
        double rm_door = 0.0;
        for (const auto& cc : cores) {
            const int64_t n = rows[cc];
            if (!n) {
                continue;
            }
            // 8 tiles: the full-sync Dst (spill to fp32 partials beyond it)
            const bool spill = n * Nt > 8;
            uint32_t sbh, sbw;
            {  // _rowsmode.subs
                uint32_t bw = 1;
                for (auto d : hw::divisors(Nt)) {
                    if (d <= 8) {
                        bw = std::max(bw, d);
                    }
                }
                uint32_t bh = 1;
                for (auto d : hw::divisors(n)) {
                    if (d * bw <= 8 && d <= bw) {
                        bh = std::max(bh, d);
                    }
                }
                sbh = spill ? bh : uint32_t(n);
                sbw = spill ? bw : uint32_t(Nt);
            }
            double cyc = double(n * Kt * Nt) * hw::mm_pair_cycles(32, sbh, sbw, w.fidelity, w.tb, kb, mm_fast_of(w));
            if (spill) {
                cyc += double((NB / sh->KCB) * n * Nt) * C::C_PACK_ACC + double(n * Nt) * C::C_COPY;
            }
            busy += cyc;
            cyc += hw::act_tail_cycles(epi.act, n * Nt, M, 32);
            // only the last K block's compute after the data (an overlap assumption, CONSTANTS_REGISTER [A])
            double t = std::max(act_end[cc], t_w) + us(cyc) * (double(kb) / double(Kt));
            if (spill) {
                double s = 0;
                for (const auto& j : cores) {
                    s += double(std::min(tot_b[j], burst[cc]));
                }
                // the core's burst completes at lat + sum_j min(B_j, B_i) / agg (processor sharing; DESIGN §2.18 L1:
                // 2-row core 38.6 us priced, ~38 measured)
                const double t_b = lat + s / agg_b;
                t = std::max(std::max(act_end[cc], t_w) + us(cyc) * (double(sh->KCB * kb) / double(Kt)),
                             std::max(t_b, w_first) + us(cyc));
            }
            if (fbias) {
                // NAT5: the bias pass after all of K and the bias block (bias_copy_out): the Dst path first packs Dst
                // to the fp32 partials (C_PACK_ACC per tile); then per tile the copy-out (C_COPY) and the bias tile's
                // unpack (C_BIAS_UNPACK), + one pass (C_COPY_PASS), as BANDS (cost_bands_sim)
                const double bc = double(n * Nt) * ((spill ? 0.0 : C::C_PACK_ACC) + (spill ? 0.0 : C::C_COPY) +
                                                    C::C_BIAS_UNPACK) +
                                  (spill ? 0.0 : C::C_COPY_PASS);
                busy += bc;
                t = std::max(t, t_wb) + us(bc);
            }
            if (epi.rm) {
                // NAT20 (DESIGN.md 2.82 "Price"): compute.cpp untilizes the core's n tile rows (whole rows, Nt tiles) one
                // call each (U) into the two-row ring; astream_out writes each datum row as one request (Rw per tile
                // row: its issue); the writer ends n Rw after the first row or one Rw after the last. The doors: n x 32
                // whole rows over the eight banks, every core its own rows (one DRAM-row region per core)
                const double U = cost2d::rm_untilize_cycles(int64_t(Nt), 1, epi.odt == Dt::BF16 && Nt >= 2, false);
                const int64_t runs = cost2d::rm_runs(Nt, w.out_perm);  // (AMM_OCOL: one request per tile)
                const double Rw = cost2d::rm_row_issue_cycles(runs);
                const double tc = std::max(t, us(cyc));
                busy += double(n) * U;
                rm_wend[cc] = tc + us(std::max(double(n) * Rw + U, double(n) * U + Rw));
                const double ob = 2.0 * hw::out_scale(epi.act, epi.odt);
                rm_door += us(double(n) * 32.0 / 8.0 * double(runs) *
                              cost2d::rm_door_seg_cycles(double(Nt * 32) * ob / double(runs), int64_t(cores.size()), f));
                t = tc + us(U);  // (its first row)
            }
            ends.emplace_back(cc, std::max(t, us(cyc)));
            tot_out += double(n * Nt * 2048) * hw::out_scale(epi.act, epi.odt);
        }
        double t_first = ends[0].second;
        for (const auto& [cc, t] : ends) {
            t_first = std::min(t_first, t);
        }
        // DRAM output at the read channel rate x 8 from the first core's end: an assumption (CONSTANTS_REGISTER §6:
        // writes priced at the read rate)
        const double t_out = out_l1 ? 0.0 : tot_out / (8 * C::CH_GBPS * 1e3);
        double end = 0;
        bool first = true;
        for (const auto& [cc, t] : ends) {
            // (NAT20: a row-major output's own row writer chain, and its row segments through the doors)
            const double v = epi.rm ? std::max(rm_wend.at(cc), t_first + std::max(t_out, out_l1 ? 0.0 : rm_door))
                                    : std::max(t + us(double(rows[cc] * Nt) * C::C_WPAGE), t_first + t_out);
            end = first ? v : std::max(end, v);
            first = false;
        }
        // KRN (DESIGN.md 2.41): a posted DRAM output closes with the fence instead of the write barrier. Fence-early
        // (astream_out.cpp; debug FENCE_EARLY=all only, KRN7): the banks written before the last tile are fenced while
        // it is computed, so one bank (the last tile's page) is read after the last write: noc::fence_cyc(1)
        end += out_l1 ? noc::at_clock_us(C::L_NOC_US, 0.0, f)
                      : (out_posted() ? us(noc::fence_cyc(fence_early_astream() ? 1 : 8))
                                      : noc::at_clock_us(C::L_WR_US, noc::G_DOOR_NS, f));
        const double T = noc::at_clock_us(C::ROWS_FIXED_US, 0.0, f) + end;  // PIN-1 (DESIGN.md 2.48)
        RowsDetail d;
        d.busy_cyc = busy * in0_k_of(epi);  // CAL2 (DESIGN §2.72): the activation format's FPU power
        const double bias_b = fbias ? double(Nt * bias_tb * int64_t(rects.size())) : 0.0;  // NAT5
        d.dram_bytes = double(in_l1 ? 0 : tot_act) + double(wb) + (out_l1 ? 0.0 : tot_out) + bias_b;
        d.noc_bytes = double(wb * int64_t(rects.size()) + (in_l1 ? tot_act : 0)) + bias_b;
        d.act_max = *std::max_element(act_vals.begin(), act_vals.end());
        std::vector<double> sv = act_vals;
        std::sort(sv.begin(), sv.end());
        d.act_med = sv[cores.size() / 2];
        d.t_w = t_w;
        d.t_ch = t_ch;
        double cm = ends[0].second;
        for (const auto& [cc, t] : ends) {
            cm = std::max(cm, t);
        }
        d.comp_max = cm;
        d.t_out = t_out;
        return std::make_pair(T, d);
    };
    const std::string wdt = dtype_name(w), fid = fid_name(w.fidelity);
    const bool d16 = !hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: a bf16 Dst's own contour
    auto act = [&](double T, const RowsDetail& d, double) {
        return clk::clock(wdt, fid,
                          (d.busy_cyc + clk::k_dram_b() * d.dram_bytes + clk::k_noc_b() * d.noc_bytes) / (T * 1e3),
                          d16);
    };
    // TDP clock fixed point (DESIGN §2.0 Clock); each run is one closed-form pass
    auto r = clk::solve_clock<RowsDetail>(run, act, C::F_MAX, 1e-3);
    r.state.clk = r.f;
    return std::make_pair(r.T, r.state);
}

}  // namespace ttnn::experimental::prim::automatmul::cost
