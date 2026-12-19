// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _bands.AutoMatmulWeight.program5. Kernel arguments are laid out exactly as the Python builder lays them out
// (the kernels are shared); cpp-op/parity checks the descriptors are identical over the sweep.

#include "bands_program.hpp"

#include <algorithm>
#include <map>
#include <set>

#include <tt_stl/assert.hpp>

#include "../amm_guard.hpp"
#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "bands_geometry.hpp"
#include "../model/cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::bands {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t cb_in0 = 0, cb_in1 = 1, cb_out = 16, cb_part = 24, cb_recv = 25;
constexpr uint32_t cb_bias = 5;  // NAT: the fused bias (this core's output columns, one bf16 tile each)
// NAT17 / NAT19 (NAT13-2, DESIGN.md "Row-major output"): a row-major output: compute.cpp untilizes cb_out into CB_RM
// (two tile rows of the core's width; amm_rm.h untilize_rows) after the last pack; astream_out writes its rows as row
// pages (amm_rm.h; posted through the fence on DRAM, never fence-early; a row flushed before its pop: AMM_RM_RING)
constexpr uint32_t CB_RM = 11;
hw::Defines rm_defines(const CallIo& io, Dt odt) {
    hw::Defines d{{"AMM_OUT_RM", std::to_string(CB_RM)},
            {"AMM_RM_M", std::to_string(io.M) + "u"},
            {"AMM_RM_N", std::to_string(io.out_n) + "u"},
            {"AMM_RM_E", odt == Dt::FP32 ? "4u" : "2u"},
            {"AMM_RM_ROWB", std::to_string(io.out_rowb) + "u"},
            {"AMM_RM_DRAM", io.out_l1 ? "0" : "1"},
            {"AMM_RM_RING", "1"}};
    if (debug::get_or("RM_ROT", "1") == "0") {  // NAT19: the probe's A / B of the writer's bank rotation (amm_rm.h)
        d.emplace_back("AMM_RM_NOROT", "1");
    }
    return d;
}

tt::DataFormat weight_format(WeightDtype d) {
    switch (d) {
        case WeightDtype::BF16: return tt::DataFormat::Float16_b;
        case WeightDtype::BF8: return tt::DataFormat::Bfp8_b;
        case WeightDtype::BF4: return tt::DataFormat::Bfp4_b;
        case WeightDtype::FP32: return tt::DataFormat::Float32;  // NAT-4
    }
    return tt::DataFormat::Invalid;
}

MathFidelity fidelity(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return MathFidelity::LoFi;
        case Fidelity::HiFi2: return MathFidelity::HiFi2;
        case Fidelity::HiFi4: return MathFidelity::HiFi4;
    }
    return MathFidelity::LoFi;
}

CBDescriptor cb(uint32_t total, const CoreRangeSet& crs, uint8_t index, tt::DataFormat fmt, uint32_t page,
                std::optional<uint32_t> tile_h) {
    CBDescriptor d;
    d.total_size = total;
    d.core_ranges = crs;
    CBFormatDescriptor f;
    f.buffer_index = index;
    f.data_format = fmt;
    f.page_size = page;
    if (tile_h.has_value()) {
        f.tile = TileDescriptor(*tile_h, 32, false);
    }
    d.format_descriptors.push_back(f);
    return d;
}

}  // namespace

std::optional<BandsGeomInfo> bands_geom_info(
    const WeightLayout& w, const Epilogue& epi, uint32_t M, std::optional<uint32_t> cb_room,
    const AutomatmulBandsProgramConfig& cfg) {
    const auto shp = shape5(w, epi, M, cfg.P, cfg.tile_h, cfg.cs, cfg.ks, cfg.l1b_kb, cb_room);
    if (!shp) {
        return std::nullopt;
    }
    const auto layp = layout(w, cfg.ks > 1 ? cfg.ks : cfg.P, cfg.cs, cfg.compact);
    if (!layp) {
        return std::nullopt;
    }
    std::set<uint32_t> wset;
    for (const auto& g : layp->groups) {
        wset.insert(g.strip.w);
    }
    const std::vector<uint32_t> widths(wset.begin(), wset.end());
    const auto& sh = *shp;
    const auto wr = width_rings(widths, sh.D, sh.NB, sh.kb, sh.spill, sh.KCB, sh.Da);
    if (!wr || widths.size() > 2) {
        return std::nullopt;
    }
    BandsGeomInfo out;
    out.wslot = ring_slot(widths, wr->first, sh.kb, sh.NB);
    out.spill = sh.spill;
    out.m_r = sh.m_r;
    out.kb = sh.kb;
    out.NB = sh.NB;
    out.D = sh.D;
    out.Da = sh.Da;
    out.th = sh.th;
    return out;
}

BandsProgram build_bands_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const AutomatmulBandsProgramConfig& cfg,
    const GatherIo* gather) {
    const uint32_t M = io.M, P = cfg.P, cs = cfg.cs, ks = cfg.ks;
    const auto shp = shape5(w, epi, M, P, cfg.tile_h, cs, ks, cfg.l1b_kb, io.cb_room);
    TT_FATAL(shp.has_value(), "automatmul BANDS: P{}c{}k{} does not fit at M={}", P, cs, ks, M);
    TT_FATAL(gather || (!io.in_sharded && !io.out_sharded), "automatmul BANDS: sharded io needs the gather program");
    const auto& sh = *shp;
    // The planner never offers a P whose last band has no rows (_bands.plan); the builder still builds one with 0
    // rows there (as Python does), but a P whose bands would start past Mt makes the Python builder write a negative
    // row count: refused here (latent in Python, forced plans only: cpp-op/PORT_STATUS.md "findings").
    TT_FATAL(
        ks > 1 || P == 1 || (P - 1) * sh.m_r <= sh.Mt,
        "automatmul BANDS: P{} starts band {} past the last row (Mt={}, m_r={})",
        P,
        P - 1,
        sh.Mt,
        sh.m_r);
    const NOC noc_a = cfg.swap ? NOC::NOC_0 : NOC::NOC_1;
    const NOC noc_w = cfg.swap ? NOC::NOC_1 : NOC::NOC_0;
    const bool noc1_a = noc_a == NOC::NOC_1;
    const auto layp = layout(w, ks > 1 ? ks : P, cs, cfg.compact);
    TT_FATAL(layp.has_value(), "automatmul BANDS: no layout");
    const Layout& lay = *layp;
    const uint32_t th = sh.th, m_r = sh.m_r, kb = sh.kb, NB = sh.NB, D = sh.D, Da = sh.Da, act_tb = sh.act_tb;
    // TINY (DESIGN.md 2.71): the program reads the input's own pages: its tile height is the input's, or the 16-row
    // half view of a 32-row input (interleaved only, half_defines below). Anything else reads the pages wrong.
    TT_FATAL(
        th == io.in_tile_h || (th == 16 && io.in_tile_h == 32 && !gather),
        "automatmul BANDS: a {}-row program on {}-row input tiles (P{}c{}k{}, M={})",
        th,
        io.in_tile_h,
        P,
        cs,
        ks,
        M);
    const uint32_t wmax = sh.wmax;

    std::set<Core> uni;
    for (const auto& br : lay.rects) {
        for (const auto& r : br.rects) {
            uni.insert(r.cores.begin(), r.cores.end());
        }
    }
    for (const auto& g : lay.groups) {
        uni.insert(g.cores.begin(), g.cores.end());
    }
    const std::vector<Core> everyone_l = hw::bbox_cores(std::vector<Core>(uni.begin(), uni.end()));
    const CoreRangeSet everyone = hw::rects_crs(everyone_l);

    std::map<Core, uint32_t> member_w;
    for (const auto& g : lay.groups) {
        for (const auto& c : g.cores) {
            member_w[c] = g.strip.w;
        }
    }
    std::set<uint32_t> wset;
    for (const auto& [c, ww] : member_w) {
        wset.insert(ww);
    }
    const std::vector<uint32_t> widths(wset.begin(), wset.end());
    TT_FATAL(widths.size() <= 2, "automatmul BANDS: {} strip widths", widths.size());
    const bool pair = hw::is_pair(epi.act);
    // (NAT-4: a block-float tile below 32 rows packs into a 64 B-aligned CB slot, as the input's: AMM_OUT_DSTRIDE)
    const uint32_t otb_raw = hw::out_tile_bytes(th, epi.odt);
    // (debug hook TOUT=raw: the unaligned slot, for the block-float tiny-output probe)
    const uint32_t otb = debug::get("TOUT") == std::optional<std::string>("raw") ? otb_raw : (otb_raw + 63) / 64 * 64;
    const auto wr = width_rings(widths, D, NB, kb, sh.spill, sh.KCB, Da);
    TT_FATAL(wr.has_value(), "automatmul BANDS: no common weight ring (D={}, NB={})", D, NB);
    const auto& Dw = wr->first;
    const uint32_t KCB = wr->second;
    uint32_t in1_tiles = 0;
    for (auto ww : widths) {
        in1_tiles = std::max(in1_tiles, kb * Dw.at(ww) * ww);
    }
    const uint32_t wslot = ring_slot(widths, Dw, kb, NB);
    hw::Defines wslot_def;
    if (wslot) {
        wslot_def.emplace_back("AMM_WSLOT", std::to_string(wslot));
    }
    const tt::DataFormat out_fmt = hw::dt_format(epi.odt);

    BandsProgram out;
    auto& pd = out.program;
    pd.cbs.push_back(cb(Da * kb * m_r * act_tb, everyone, cb_in0, hw::dt_format(epi.idt), act_tb, th));
    pd.cbs.push_back(cb(m_r * (pair ? wmax / 2 : wmax) * otb, everyone, cb_out, out_fmt, otb, th));
    const bool d32 = hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: the partials in the Dst's format
    const uint32_t ptb = hw::part_tile_bytes(th, d32);
    const tt::DataFormat pfmt = d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    pd.cbs.push_back(cb(((sh.spill || epi.bias) ? m_r * wmax : 1) * ptb, everyone, cb_part, pfmt, ptb, th));
    if (epi.bias) {
        TT_FATAL(!pair, "automatmul BANDS: a fused bias needs no SwiGLU");
        // NAT: the bias's dtype; NAT6 (R9b): in the input's th x 32 tiles (th < 32: tiny-tile input, as tt-metal's bias)
        const uint32_t btb = hw::dt_tile_bytes(epi.bdt, th);
        pd.cbs.push_back(cb(wmax * btb, everyone, cb_bias, hw::dt_format(epi.bdt), btb, th));
    }
    pd.cbs.push_back(cb(in1_tiles * w.tb, everyone, cb_in1, weight_format(w.wdtype), w.tb, std::nullopt));
    if (ks > 1) {
        pd.cbs.push_back(cb((ks - 1) * m_r * wmax * ptb, everyone, cb_recv, pfmt, ptb, th));
    }
    uint32_t cb_bytes = 0;
    for (const auto& c : pd.cbs) {
        cb_bytes += c.total_size;
    }
    TT_FATAL(cb_bytes <= cb_budget5(std::nullopt, io.cb_room), "automatmul BANDS: CBs {} KB > budget", cb_bytes / 1024);
    out.cb_bytes = cb_bytes;

    auto xy = [&](const Core& c) {
        const auto& v = w.co.at(c);
        return (v[0] << 16) | v[1];
    };
    std::map<Core, std::vector<uint32_t>> w_rt, a_rt;
    for (const auto& c : everyone_l) {
        w_rt[c] = std::vector<uint32_t>(21, 0);
        a_rt[c] = std::vector<uint32_t>(epi.bias ? 35 : 34, 0);  // (NAT: 34 = the bias address)
    }
    const uint32_t waddr = io.w_addr;
    std::map<Core, std::pair<const Group*, uint32_t>> member_of;
    // ISR (2026-12-04): the weight readers' static request VC per bank from the program's request routes
    // (cost::door_vcs = _cost_bands.door_vcs: no bank's requests queue behind another door's backlog on a shared VC)
    std::vector<std::pair<Core, uint32_t>> vc_readers;
    for (const auto& g : lay.groups) {
        for (const auto& [bi, rd, partners] : wstream_readers(g, ks)) {
            vc_readers.emplace_back(rd, g.strip.bank);
        }
    }
    const auto vcs = cost::door_vcs(w, vc_readers, cfg.swap ? 1 : 0);
    for (const auto& g : lay.groups) {
        const auto& st = g.strip;
        std::vector<uint32_t> rows = st.row_stride ? std::vector<uint32_t>{st.w * w.tb, st.row_stride}
                                                   : std::vector<uint32_t>{0, 0};
        const uint32_t wb = kb * st.w * w.tb;
        const uint32_t Gw = chunk_blocks(NB, Dw.at(st.w), wb, 49152);
        const uint32_t vc = vcs.at(st.bank);
        for (const auto& [bi, rd, partners] : wstream_readers(g, ks)) {
            const uint32_t row_b = st.row_stride ? st.row_stride : st.w * w.tb;
            const uint32_t off = st.off_tiles * w.tb + (ks > 1 ? bi * sh.Kt * row_b : 0);
            TT_FATAL(partners.size() <= WSTREAM_PARTNER_SLOTS, "automatmul BANDS: {} weight partners", partners.size());
            std::vector<uint32_t> a{1, NB, kb * st.w, 0, st.bank, waddr + off, static_cast<uint32_t>(partners.size())};
            for (const auto& c : partners) {
                a.push_back(xy(c));
            }
            a.resize(7 + WSTREAM_PARTNER_SLOTS, 0);
            a.insert(a.end(), {Gw, Dw.at(st.w), vc, 8, 1});
            a.insert(a.end(), rows.begin(), rows.end());
            w_rt[rd] = a;
            out.io_slots.push_back(IoSlot{0, rd, 5, 1, off});
            for (const auto& c : partners) {
                std::vector<uint32_t> p{2, NB, kb * st.w, xy(rd)};
                p.resize(14, 0);
                p.insert(p.end(), {Gw, Dw.at(st.w), 0, 0, 0, 0, 0});
                w_rt[c] = p;
            }
        }
        for (uint32_t bi = 0; bi < g.cores.size(); ++bi) {
            member_of[g.cores[bi]] = {&g, bi};
        }
    }
    // activation chunking (see program5)
    const double strip_b = static_cast<double>(wmax) * sh.Kt * w.tb;
    const double ratio = strip_b / (static_cast<double>(NB) * m_r * kb * act_tb);
    uint32_t acap = ratio < 0.6 ? (th < 32 ? 131072 : 65536) : (ratio <= 1.5 ? 65536 : 32768);
    const bool in_l1 = io.in_l1;
    // interleaved L1 input: four senders share the chunks (program5); the gather variant: only for bank-major strips
    // over a long K (program_gather's `par`)
    const bool l1_par = gather ? (gather->ig.has_value() && P <= 2 && NB >= 8 && Da >= NB && w.kt8 > 0 &&
                                  sh.Kt * m_r >= 64)
                               : (in_l1 && P <= 2 && NB >= 8);
    if (l1_par) {
        acap = std::min(acap, std::max<uint32_t>(1, NB / 4) * m_r * kb * act_tb);
    }
    const uint32_t Ga = chunk_blocks(NB, Da, m_r * kb * act_tb, acap);
    const uint32_t nchunk = (NB + Ga - 1) / Ga;
    const uint32_t a_addr = io.a_addr, o_addr = io.out_addr;
    // the gather program's sender count and order per group (one group per band); GRD: when the bands' senders would
    // break K6 (a sender away from its rectangle's start corner wraps its tree through another band: the forced decode
    // K split), every group keeps its start-corner sender only (S = 1); s_force is left as asked (the launch check then
    // refuses it). DESIGN.md §1.2 K6.
    auto gather_senders = [&](const std::vector<Core>& members, const std::vector<Rect>& rects, uint32_t cap) {
        const uint32_t s_max = gather->s_force.value_or(
            (l1_par || (gather->ig.has_value() && th < 32)) ? S_MAX : (P <= 2 ? (th < 32 ? 2u : 1u) : S_MAX));
        const uint32_t S =
            Da >= NB ? std::min({s_max, nchunk, static_cast<uint32_t>(members.size()), S_MAX, cap}) : 1u;
        std::vector<std::vector<Core>> sides;
        for (const auto& r : rects) {
            std::set<Core> rc(r.cores.begin(), r.cores.end());
            std::vector<Core> sd;
            for (const auto& c : members) {
                if (rc.contains(c)) {
                    sd.push_back(c);
                }
            }
            sides.push_back(sd);
        }
        std::vector<Core> order;  // zip_longest of the sides
        size_t longest = 0;
        for (const auto& sd : sides) {
            longest = std::max(longest, sd.size());
        }
        for (size_t i = 0; i < longest; ++i) {
            for (const auto& sd : sides) {
                if (i < sd.size()) {
                    order.push_back(sd[i]);
                }
            }
        }
        if (order.empty()) {
            order = members;
        }
        order = start_corner_order(w, order, rects, noc1_a);
        return std::vector<Core>(order.begin(), order.begin() + std::min<size_t>(S, order.size()));
    };
    auto sorted_members = [](const BandRects& br) {
        std::vector<Core> m(br.members.begin(), br.members.end());
        std::stable_sort(m.begin(), m.end(), [](const Core& a, const Core& b) {
            return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first);
        });
        return m;
    };
    uint32_t gather_cap = S_MAX;
    if (gather && !gather->s_force && guard::enabled()) {
        for (const auto& geo : *cost::guard_geometries(w)) {  // HRV2: the column model and every die (DESIGN.md 2.53)
            std::vector<guard::Mcast> mcs;
            for (uint32_t bi = 0; bi < lay.rects.size(); ++bi) {
                const auto& br = lay.rects[bi];
                for (const auto& s : gather_senders(sorted_members(br), br.rects, S_MAX)) {
                    for (const auto& r : br.rects) {
                        const bool in = std::find(r.cores.begin(), r.cores.end(), s) != r.cores.end();
                        if (r.cores.size() - (in ? 1 : 0) == 0) {
                            continue;
                        }
                        guard::Mcast m;
                        m.noc = noc1_a ? 1 : 0, m.src = guard::phys_of(geo, s), m.chain = "g/" + std::to_string(bi);
                        m.rect = guard::rect_phys(geo, {int(r.noc0[0]), int(r.noc0[1]), int(r.noc0[2]), int(r.noc0[3])});
                        mcs.push_back(std::move(m));
                    }
                }
            }
            if (!guard::mcast_violations(mcs, guard::receivers(geo)).empty()) {
                gather_cap = 1;
            }
        }
    }
    for (uint32_t bi = 0; bi < lay.rects.size(); ++bi) {
        const auto& br = lay.rects[bi];
        std::vector<Core> band_members(br.members.begin(), br.members.end());
        std::stable_sort(band_members.begin(), band_members.end(), [](const Core& a, const Core& b) {
            return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first);
        });
        std::vector<std::pair<std::vector<Core>, std::vector<Rect>>> groups{{band_members, br.rects}};
        if (gather) {
            // program_gather: one group per band over the band's own rectangles (no aside / onerect regrouping)
        } else if (cfg.act == BandsActGroups::Aside && br.rects.size() > 1) {
            groups.clear();
            for (const auto& r : br.rects) {
                std::set<Core> rc(r.cores.begin(), r.cores.end());
                std::vector<Core> m;
                for (const auto& c : band_members) {
                    if (rc.contains(c)) {
                        m.push_back(c);
                    }
                }
                if (!m.empty()) {
                    groups.emplace_back(m, std::vector<Rect>{r});
                }
            }
        } else if (cfg.act == BandsActGroups::OneRect && br.rects.size() > 1) {
            uint32_t x0 = UINT32_MAX, y0 = UINT32_MAX, x1 = 0, y1 = 0;
            for (const auto& r : br.rects) {
                x0 = std::min({x0, r.noc0[0], r.noc0[2]});
                x1 = std::max({x1, r.noc0[0], r.noc0[2]});
                y0 = std::min({y0, r.noc0[1], r.noc0[3]});
                y1 = std::max({y1, r.noc0[1], r.noc0[3]});
            }
            Rect box;
            box.noc0 = {x0, y0, x1, y1};
            for (const auto& c : everyone_l) {
                const auto& v = w.co.at(c);
                if (x0 <= v[0] && v[0] <= x1 && y0 <= v[1] && v[1] <= y1) {
                    box.cores.push_back(c);
                }
            }
            groups = {{band_members, {box}}};
        }
        for (const auto& [members, rects] : groups) {
            uint32_t S;
            if (gather) {
                S = static_cast<uint32_t>(gather_senders(members, rects, gather_cap).size());
            } else {
                S = act_senders(P, th, Da >= NB, l1_par, nchunk, members.size());
            }
            std::vector<std::vector<Core>> sides;
            for (const auto& r : rects) {
                std::set<Core> rc(r.cores.begin(), r.cores.end());
                std::vector<Core> s;
                for (const auto& c : members) {
                    if (rc.contains(c)) {
                        s.push_back(c);
                    }
                }
                sides.push_back(s);
            }
            std::vector<Core> order;  // zip_longest of the sides
            size_t longest = 0;
            for (const auto& s : sides) {
                longest = std::max(longest, s.size());
            }
            for (size_t i = 0; i < longest; ++i) {
                for (const auto& s : sides) {
                    if (i < s.size()) {
                        order.push_back(s[i]);
                    }
                }
            }
            if (order.empty()) {
                order = members;
            }
            order = start_corner_order(w, order, rects, noc1_a);
            const std::vector<Core> senders(order.begin(), order.begin() + std::min<size_t>(S, order.size()));
            const uint32_t nrecv = members.size() - 1;
            for (const auto& c : members) {
                const auto& [g, gbi] = member_of.at(c);
                const auto& st = g->strip;
                auto it = std::find(senders.begin(), senders.end(), c);
                const uint32_t me = it != senders.end() ? static_cast<uint32_t>(it - senders.begin()) : 0xFF;
                std::vector<uint32_t> rect_args;
                uint32_t nrect = rects.size();
                if (me != 0xFF) {
                    std::tie(rect_args, nrect) = mc_rect_args(rects, c, noc1_a);
                }
                rect_args.resize(10, 0);
                std::vector<uint32_t> sxy;
                for (const auto& t : senders) {
                    sxy.push_back(xy(t));
                }
                sxy.resize(4, 0);
                const Core root = g->cores[0];
                std::vector<uint32_t> a{1, a_addr, o_addr, NB, kb, m_r, ks > 1 ? 0 : bi * m_r, S, me};
                a.insert(a.end(), sxy.begin(), sxy.end());
                a.insert(a.end(), rect_args.begin(), rect_args.end());
                a.insert(
                    a.end(),
                    {nrect,
                     nrecv,
                     st.c0,
                     st.w,
                     (ks == 1 || bi == 0) ? 1u : 2u,
                     Ga,
                     ks > 1 ? bi * NB : 0,
                     xy(root),
                     bi > 0 ? bi - 1 : 0,
                     (ks > 1 && bi == 0) ? ks - 1 : 0,
                     ks > 1 ? m_r : std::min(m_r, sh.Mt - bi * m_r)});
                if (epi.bias) {
                    a.push_back(io.bias_addr);
                }
                a_rt[c] = a;
                out.io_slots.push_back(IoSlot{1, c, 1, 0, 0});
                out.io_slots.push_back(IoSlot{1, c, 2, 2, 0});
                if (epi.bias) {
                    out.io_slots.push_back(IoSlot{1, c, 34, 3, 0});
                }
            }
        }
    }
    const uint32_t skip_read = 0, skip_comp = 0, act_skip = 0, no_out = 0;
    const std::string kdir = io.kernel_dir;

    KernelDescriptor wk;
    wk.kernel_source = kdir + "/wstream.cpp";
    wk.source_type = KernelDescriptor::SourceType::FILE_PATH;
    wk.core_ranges = everyone;
    wk.compile_time_args = {cb_in1, w.tb, 0, SEM_WV, SEM_WC, skip_read};
    for (const auto& [c, v] : w_rt) {
        wk.runtime_args.emplace_back(CoreCoord{c.first, c.second}, v);
    }
    wk.defines = wslot_def;
    // ISR-5 (_l1s.program_gather): an L1-sharded output is written on NoC0 by the weight kernel (l1s_astream.cpp
    // AMM_OUT_NOCW: mailbox in cb_part, semaphores NSEM5 and NSEM5 + 1)
    const bool outw = gather && gather->og.has_value() && noc_w == NOC::NOC_0;
    hw::Defines ow_def;
    if (outw) {
        TT_FATAL(th * 32 * 4 >= 32 * 16, "automatmul: cb_part holds AMM_OW_BATCH mailbox entries");
        ow_def.emplace_back("AMM_OUT_NOCW", std::to_string(cb_part));
        ow_def.emplace_back("AMM_OW_SEM", std::to_string(NSEM5));
    }
    wk.defines.insert(wk.defines.end(), ow_def.begin(), ow_def.end());
    wk.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = noc_w};

    const uint32_t in_dram = io.in_l1 ? 0 : 1;
    const uint32_t out_Nt = pair ? w.Nt / 2 : w.Nt;
    std::vector<uint32_t> a_ct;
    if (gather) {  // l1s_astream.cpp: shard geometries and core tables
        auto geom = [&](const std::optional<ShardGeom>& g) -> std::pair<std::vector<uint32_t>, std::vector<uint32_t>> {
            if (!g.has_value()) {
                return {{1, 1, 1, 0}, {}};
            }
            std::vector<uint32_t> tab;
            for (const auto& c : g->cores) {
                tab.push_back(xy(c));
            }
            return {{g->mh, g->kw, g->ncol, g->nsh}, tab};
        };
        const auto [igw, itab] = geom(gather->ig);
        const auto [ogw, otab] = geom(gather->og);
        const uint32_t in_mode = gather->ig.has_value() ? 2 : in_dram;
        a_ct = {cb_in0, cb_out, w.Kt, out_Nt, Da, SEM_AV0, SEM_AC, in_mode, w.kt8, w.kr,
                gather->og.has_value() ? 1u : 0u, cb_part, cb_recv, SEM_AV0 + S_MAX};
        a_ct.insert(a_ct.end(), igw.begin(), igw.end());
        a_ct.insert(a_ct.end(), ogw.begin(), ogw.end());
        a_ct.insert(a_ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
        a_ct.insert(a_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
        if (epi.bias) {  // (l1s_astream.cpp: the bias accessor before the shard tables)
            a_ct.insert(a_ct.end(), io.bias_accessor_ct.begin(), io.bias_accessor_ct.end());
        }
        a_ct.insert(a_ct.end(), itab.begin(), itab.end());
        a_ct.insert(a_ct.end(), otab.begin(), otab.end());
    } else {
        // NAT5 in0_column_offset: Kt_in (compile arg 2) is the wider activation's width, AMM_IN_KOFF the window's start
        TT_FATAL(!epi.ktf || (w.kt8 == 0 && th == 32 && !io.in_sharded),
                 "automatmul BANDS: in0_column_offset needs natural K order, 32-row tiles, an interleaved input");
        a_ct = {cb_in0, cb_out, epi.ktf ? epi.ktf : w.Kt, out_Nt, Da, SEM_AV0, SEM_AC, act_skip, no_out, in_dram, w.kt8, w.kr};
        a_ct.insert(a_ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
        a_ct.insert(a_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
        a_ct.insert(a_ct.end(), {cb_part, cb_recv, SEM_AV0 + S_MAX});
        if (epi.bias) {  // (astream_out.cpp: after the K-split args)
            a_ct.insert(a_ct.end(), io.bias_accessor_ct.begin(), io.bias_accessor_ct.end());
        }
    }
    KernelDescriptor ak;
    ak.kernel_source = kdir + (gather ? "/l1s_astream.cpp" : "/astream_out.cpp");
    ak.source_type = KernelDescriptor::SourceType::FILE_PATH;
    ak.core_ranges = everyone;
    ak.compile_time_args = a_ct;
    for (const auto& [c, v] : a_rt) {
        ak.runtime_args.emplace_back(CoreCoord{c.first, c.second}, v);
    }
    if (w.out_perm) {
        ak.defines.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
    }
    if (pair) {
        ak.defines.emplace_back("AMM_OUT_PAIR", "1");
    }
    if (epi.bias) {
        ak.defines.emplace_back("AMM_BIAS", std::to_string(cb_bias));
    }
    if (epi.ktf && !gather) {
        ak.defines.emplace_back("AMM_IN_KOFF", std::to_string(epi.koff));  // NAT5
    }
    if (otb != otb_raw) {
        ak.defines.emplace_back("AMM_OUT_DSTRIDE", std::to_string(otb));
    }
    if (!gather && act_tb != hw::dt_tile_bytes(epi.idt, th)) {
        // NAT-4 (NAT-5): block-float pages in 16-row tiles: the CB slots are 64 B-aligned pages (AMM_IN_DSTRIDE, the
        // read size), the source pages sit at the buffer's aligned page size in each bank (AMM_IN_PSTRIDE)
        ak.defines.emplace_back("AMM_IN_DSTRIDE", std::to_string(act_tb));
        ak.defines.emplace_back("AMM_IN_PSTRIDE",
                                std::to_string(io.a_pstride ? io.a_pstride : hw::dt_tile_bytes(epi.idt, th)));
    }
    if (!gather && th == 16 && io.in_tile_h == 32) {  // half_defines: the 16-row view of a 32-row input
        ak.defines.emplace_back("ROWS_HALF", "1");
        ak.defines.emplace_back("ROWS_HALF_ZERO", "1");
    }
    if (!gather && !io.out_l1 && noc1_a) {  // BSM2 out_wvc_defines: DRAM output on NoC1, banks 4-7 on VC 3
        ak.defines.emplace_back("AMM_OUT_WVC", "1");
    }
    // KRN (DESIGN.md 2.41): a DRAM interleaved output's pages go posted, each writer fencing its own (amm_ow_fence.h)
    if (!io.out_l1 && !io.out_sharded && !(gather && gather->og.has_value()) && out_posted()) {
        ak.defines.emplace_back("AMM_OUT_POSTED", "1");
        if (fence_early_astream() && !epi.rm) {  // KRN7: BANDS keeps the flush-first fence by default (DESIGN.md 2.41)
            ak.defines.emplace_back("AMM_FENCE_EARLY", "1");
        }
    }
    ak.defines.insert(ak.defines.end(), ow_def.begin(), ow_def.end());
    if (epi.rm) {  // NAT17 (NAT13-2)
        TT_FATAL(!gather && th == 32 && io.in_tile_h == 32 && !pair && io.out_rowb != 0 && !io.out_sharded,
                 "automatmul BANDS: a row-major output needs 32-row tiles, interleaved I/O, no SwiGLU");
        const auto rd = rm_defines(io, epi.odt);
        ak.defines.insert(ak.defines.end(), rd.begin(), rd.end());
        pd.cbs.push_back(cb(std::min<uint32_t>(2, m_r) * wmax * otb, everyone, CB_RM, out_fmt, otb, th));
    }
    ak.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = noc_a};

    ComputeConfigDescriptor cc;
    cc.math_fidelity = fidelity(w.fidelity);
    cc.fp32_dest_acc_en = d32;
    cc.dst_full_sync_en = true;
    cc.math_approx_mode = false;
    cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);  // p32_partials
    if (d32) {
        cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (epi.fp32_out() && !epi.bias) {  // (a fused bias unpacks the partials to SrcA for the add)
        cc.unpack_to_dest_mode[cb_part] = UnpackToDestMode::UnpackToDestFp32;
    }
    auto subs = [&](uint32_t ww) -> std::pair<uint32_t, uint32_t> {
        uint32_t sbw = 1;
        for (auto d : hw::divisors(ww)) {
            if (d <= 8) {
                sbw = std::max(sbw, d);
            }
        }
        uint32_t sbh = m_r;
        if (sh.spill) {
            sbh = 1;
            for (auto d : hw::divisors(m_r)) {
                if (d * sbw <= 8 && d <= sbw) {
                    sbh = std::max(sbh, d);
                }
            }
        }
        return {sbh, sh.spill ? sbw : ww};
    };
    const uint32_t wa = widths.front(), wb_ = widths.back();
    const auto [sa_h, sa_w] = subs(wa);
    const auto [sb_h, sb_w] = subs(wb_);
    KernelDescriptor ck;
    ck.kernel_source = kdir + "/compute.cpp";
    ck.source_type = KernelDescriptor::SourceType::FILE_PATH;
    ck.core_ranges = everyone;
    ck.compile_time_args = {cb_in0, cb_in1, cb_out, cb_part, m_r, wa, kb, NB, sa_h, sa_w,
                            static_cast<uint32_t>(sh.spill), KCB, static_cast<uint32_t>(sh.a_res),
                            static_cast<uint32_t>(sh.w_res), skip_comp, wb_, sb_h, sb_w, cb_recv};
    for (const auto& c : everyone_l) {
        auto it = member_of.find(c);
        const bool member = it != member_of.end();
        const uint32_t bi = member ? it->second.second : 0;
        const uint32_t ks_role = (ks == 1 || !member) ? 0 : (bi == 0 ? 1 : 2);
        const uint32_t mw = member_w.contains(c) ? member_w.at(c) : wa;
        ck.runtime_args.emplace_back(
            CoreCoord{c.first, c.second}, std::vector<uint32_t>{member ? 1u : 0u, mw != wa ? 1u : 0u, ks_role, ks - 1});
    }
    // NWT R2: transposed-tile storage: each in1 tile transposed in the unpacker (matmul_block, no row loop)
    ck.defines = w.tr_tiles() ? hw::Defines{{"AMM_IN1_TR", "1"}} : hw::fast_mm_defines(th);
    if (otb_raw % 64 || debug::get("TOUT") == std::optional<std::string>("reconf")) {
        // NAT-4: a block-float output in tiny tiles: the packer reconfigured to cb_out before the final pack in every
        // path (SPILL 0 packed it on the hw-startup configuration and returned garbage at M 16)
        ck.defines.emplace_back("AMM_OUT_RECONF", "1");
    }
    const auto ad = hw::act_defines(epi.act, hw::act_half(epi.act, M, th), epi.odt);
    ck.defines.insert(ck.defines.end(), ad.begin(), ad.end());
    ck.defines.insert(ck.defines.end(), wslot_def.begin(), wslot_def.end());
    if (epi.bias) {
        ck.defines.emplace_back("AMM_BIAS", std::to_string(cb_bias));
    }
    if (epi.rm) {
        ck.defines.emplace_back("AMM_OUT_RM", std::to_string(CB_RM));  // NAT17: the untilize pass after the last pack
        if (epi.odt == Dt::BF16) {
            ck.defines.emplace_back("AMM_RM_FAST", "1");  // NAT19: tt-metal's fast untilize (bf16)
        }
    }
    ck.config = cc;

    pd.kernels.push_back(std::move(wk));
    pd.kernels.push_back(std::move(ak));
    pd.kernels.push_back(std::move(ck));
    for (uint32_t i = 0; i < NSEM5 + (outw ? 2u : 0u); ++i) {
        SemaphoreDescriptor s;
        s.id = i;
        s.core_ranges = everyone;
        s.initial_value = 0;
        pd.semaphores.push_back(s);
    }
    out.cores = everyone_l.size();
    out.members = member_of.size();
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::bands
