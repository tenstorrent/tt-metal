// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The call path's decisions (call_path.hpp): route, CB room, and the conversion terms around the planner's price.
// DESIGN §2.1, §2.7, §2.22.

#include "call_path.hpp"

#include <cctype>

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#if __has_include(<tt-metalium/mesh/allocator.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/allocator.hpp>
#else
#include <tt-metalium/allocator.hpp>
#endif
#if __has_include(<tt-metalium/memory/buffer/buffer_types.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#else
#include <tt-metalium/buffer_types.hpp>
#endif
#if __has_include(<tt-metalium/vocabulary/hal_types.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/vocabulary/hal_types.hpp>
#else
#include <tt-metalium/hal_types.hpp>
#endif
#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../bands/bands_geometry.hpp"
#include "cost_bands_internal.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

namespace {
constexpr uint32_t L1_BUDGET5 = 1400 * 1024, L1_CB_BUDGET_2D = 1400 * 1024;
constexpr double CH_GBPS = noc::CH_GBPS;  // FIT2 (DESIGN §2.48): one copy of the measured channel rate
constexpr uint32_t ACT_AHEAD = 2;
constexpr std::array<double, 6> ROOM_SPLITS{0.2, 0.25, 0.3, 0.35, 0.4, 0.5};
}  // namespace

uint32_t cb_room_from_allocator(tt::tt_metal::distributed::MeshDevice* device, uint32_t extra_per_bank) {
    // ttnn.get_memory_view's block addresses are relative to the allocator's L1 base (r14: the absolute lowest
    // address is 112 KB higher): the room counts from there
    const auto low = device->lowest_occupied_compute_l1_address();
    const int64_t l1_base = int64_t(device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
    const int64_t base = low.has_value() ? int64_t(*low) - l1_base
                                         : int64_t(device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1));
    const int64_t room = std::max<int64_t>(0, base - extra_per_bank);
    return uint32_t(room / CB_ROOM_STEP * CB_ROOM_STEP);
}

std::optional<uint32_t> call_cb_room(uint32_t room) {
    if (room >= std::max(L1_CB_BUDGET_2D, L1_BUDGET5)) {
        return std::nullopt;
    }
    return room;
}

CallPlan plan_call(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1) {
    if (epi.act && epi.act->op == "UNARY" && th == 32 && w.tw == 32 && !epi.tern &&
        std::holds_alternative<std::monostate>(force)) {  // (NAT17: not with GCL5's fused addcmul, applied after the op)
        // (ttnn's unary takes 32x32 tiles: not tiny-tile inputs, nor a weight in 32x16 tiles, whose output is in
        // [32, 16] tiles (NAT8, exabox 292041): fused only)
        // NAT13: the fused plan against the plan without the op plus ttnn.unary_chain after it (the head's route for
        // these ops); the cheaper runs, a tie keeps the fused one (no op after the call)
        CostEpi eu = epi;
        eu.act.reset();
        const CallPlan fused = plan_call_one(w, epi, cb_room, M, th, force, in_l1, out_l1);
        std::optional<CallPlan> unf;
        try {
            unf = plan_call_one(w, eu, cb_room, M, th, force, in_l1, out_l1);
        } catch (const std::invalid_argument&) {
        }
        const uint32_t out_N = w.N;
        if (unf && unf->plan.t_us + unary_after_us(*epi.act, M, out_N, epi.odt, w.gx * w.gy) < fused.plan.t_us) {
            unf->act_after = true;
            return *unf;
        }
        return fused;
    }
    return plan_call_one(w, epi, cb_room, M, th, force, in_l1, out_l1);
}

double unary_after_us(const ActKey& key, uint32_t M, uint32_t out_N, Dt odt, uint32_t cores) {
    const auto c = hw::unary_cycles(key);
    const double tiles = std::ceil(double(M) / 32.0) * std::ceil(double(out_N) / 32.0);
    const double per_core = std::ceil(tiles / double(std::max<uint32_t>(1, cores)));
    const double comp_us = (per_core * (c.tile + C::C_COPY + C::C_PACK_BF16) + c.call) / (C::F_MAX * 1e3);
    const double ob = double(hw::dt_tile_bytes(odt, 32)) / 1024.0;
    const double bytes_us = 2.0 * double(M) * double(out_N) * ob / (CONV_GBPS * 1e3);
    return CONV_FIXED_US + std::max(comp_us, bytes_us);
}

CallPlan plan_call_one(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1) {
    CostEpi e = epi;
    e.half32 = false;
    Planner pl(w, e, cb_room);
    CallPlan r{pl.plan(M, th, force, in_l1, out_l1).first, false};
    // (the half-tile view reads / writes the top or bottom 16 rows of a 32-row tile as contiguous bytes: bf16 / fp32
    // only; a block-float tile keeps its exponents apart from its mantissas)
    // (a fused bias needs 32-row tiles: its bias CB holds 32-row bf16 tiles)
    const bool half_ok = epi.idt == Dt::BF16 && (epi.odt == Dt::BF16 || epi.odt == Dt::FP32) && !epi.bias && !w.il &&
                         !epi.tra && !epi.coff && !w.subdev && !epi.tern;  // (NAT-4: 1D / 2D only; GCL5: 2D's addcmul)
    if (std::holds_alternative<std::monostate>(force) && th == 32 && M <= 16 && half_ok) {
        CostEpi e16 = epi;
        e16.half32 = true;
        Planner pl16(w, e16, cb_room);
        auto p16 = pl16.plan(M, 16, std::monostate{}, in_l1, out_l1).first;
        if (p16.t_us < r.plan.t_us) {
            r = {p16, true};
        }
    }
    return r;
}


L1sChoice l1s_choice(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th, bool in_l1,
    bool out_l1, bool in_sharded, bool out_sharded, bool force_2d, const std::optional<std::string>& force,
    const std::map<std::string, uint32_t>& ov, bool gather_asked, uint32_t in_mh, uint32_t in_kw, uint64_t out_sg, uint64_t in_sg) {
    L1sChoice out;
    Planner pl(w, epi, cb_room);
    pl.out_sg = out_sg;  // PRVB2
    pl.in_sg = in_sg;    // R2D2
    std::optional<PlanC> p;
    // NAT: the 2D plan on the tensors as they are (an L1-sharded input through the tt in0 sender, a sharded output
    // through the writers' TensorAccessor); NAT7: on tiny tiles too (Planner::tiny2d_ok; the bias added after)
    auto native2d = [&](bool with1d = true) -> std::optional<PlanC> {
        if (th != 32 && !pl.tiny2d_ok(th)) {
            return std::nullopt;
        }
        auto pn = in_sharded ? pl.plan2d_sharded(M, out_l1, in_mh, in_kw, th) : pl.plan2d(M, in_l1, out_l1, std::nullopt, th);
        // NAT7: the 1D program on the tensors as they are too (the tt in0 sender's TensorAccessor reads the shards: one
        // reader, its page rate the L1 page's, cost1d in_l1; the in1 writers' TensorAccessor writes an L1-sharded output)
        if (with1d && cost1d::enabled() && w.batch == 1) {
            if (auto p1 = pl.plan1d(M, in_sharded || in_l1, out_sharded || out_l1, std::nullopt, th, in_sharded)) {
                if (!pn || p1->t_us < pn->t_us) {
                    pn = p1;
                }
            }
        }
        // (TINY2, NAT7-3: a bias on tiny tiles is fused by the 1D / 2D plans, no add after)
        return pn;
    };
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul: the native 2D plan only (no 1D, no GATHER, no conversion route)
    if (epi.tern) {
        auto pn = native2d(false);
        if (!pn || pn->mode != "2D" || in_sharded || (force.has_value() && *force != "2D") || !ov.empty()) {
            throw std::invalid_argument("the fused addcmul runs in the native 2D plan only (interleaved input, "
                                        "32-row tiles; no other plan forced)");
        }
        out.interleaved = pn;
        out.native2d = true;
        return out;
    }
    // NAT7 (R8): the conversion route, the last resort where no native plan fits (and plan "1D" / "ROWS"): the
    // interleaved plan on an L1 (or DRAM) copy of the input, the output converted back; priced with the copies
    auto route = [&]() -> std::optional<PlanC> {
        try {
            Force fr = std::monostate{};
            if (force.has_value() && (*force == "1D" || *force == "ROWS" || *force == "2D")) {
                fr = *force;
            }
            auto pi = pl.plan(M, th, fr, in_sharded || in_l1, out_sharded || out_l1).first;
            const uint32_t out_N = hw::is_pair(epi.act) ? w.n_half : w.N;
            const double ib = double(hw::dt_tile_bytes(epi.idt, 32)) / 1024.0, ob = double(hw::dt_tile_bytes(epi.odt, 32)) / 1024.0;
            pi.t_us += conversion_us(in_sharded ? double(uint64_t(M) * w.K) * ib : 0.0,
                                     out_sharded ? double(uint64_t(M) * out_N) * ob : 0.0);
            return pi;
        } catch (const std::invalid_argument&) {
            return std::nullopt;
        }
    };
    if (force_2d) {
        if (auto pn = native2d(false)) {
            out.interleaved = pn;
            out.native2d = true;
        } else {
            out.interleaved = route();  // NAT7 (R8 iv): no 2D plan on the shards fits: the route's 2D
        }
        return out;
    }
    Force f = std::string("BANDS");  // _l1s.matmul: w.plan(M, force=plan if plan is not None else "BANDS")
    if (force.has_value()) {
        // NAT7 (R8 iv): ROWS / 1D read and write interleaved tensors only: served through the conversion route
        // (coordinator 2026-12-18: no refusal), priced
        if (*force == "1D" || *force == "ROWS") {
            out.interleaved = route();
            return out;
        }
        f = std::all_of(force->begin(), force->end(), [](unsigned char c) { return std::isdigit(c) != 0; }) &&
                    !force->empty()
                ? Force(uint32_t(std::stoul(*force)))
                : Force(*force);
    }
    // (NAT-4 / NAT7: a weight read tile by tile, transpose_a and a sub-device have no BANDS, so no GATHER)
    const bool tiles_only = w.il || epi.tra || w.subdev;
    if (tiles_only || (!force.has_value() && !gather_asked && M > BANDS_MAX_M)) {
        p.reset();  // FIX-2: BANDS is priced only up to BANDS_MAX_M unless asked for (as the interleaved planner)
    } else {
        try {
            p = pl.plan(M, th, f, in_l1, out_l1).first;
        } catch (const std::invalid_argument&) {
            p.reset();
        }
    }
    // NAT: the native 2D plan against GATHER (above one row tile, for a weight read tile by tile at any M); NAT7 (R8):
    // also wherever GATHER does not fit (M <= 32 included). The conversion route only where neither fits
    // (NAT7: on tiny tiles the 1D / 2D programs are priced beside GATHER (coordinator 2026-12-18, NAT10 QB2 292623:
    // BANDS 1.80 of tt at 16x32 M 256, the tiny 2D 0.885); debug hook TINY2D=0: only where GATHER has no plan, A / B)
    const bool tiny_vs_gather = th == 32 || !p || debug::get_or("TINY2D", "") != "0";
    if (!force.has_value() && ov.empty() && (M > 32 || tiles_only || !p) && tiny_vs_gather) {
        if (auto pn = native2d()) {
            if (epi.bias && hw::is_pair(epi.act)) {  // NAT: the 2D plan adds a bias after the call only with SwiGLU
                pn->t_us += bias_add_us(M, hw::is_pair(epi.act) ? w.n_half : w.N, epi.odt);
            }
            if (!p || p->mode != "BANDS" || pn->t_us < p->t_us) {
                out.interleaved = pn;
                out.native2d = true;
                return out;
            }
        }
    }
    // NAT15 (DESIGN.md 2.75): block-float outputs in th < 32 tiles run GATHER again: l1s_astream.cpp reads each tile
    // from its 64 B CB slot (AMM_OUT_DSTRIDE) since tcheda/automatmul-nat15h (exabox 293725 QB2: right on 4 dies, race
    // clean); the conversion route the head hotfix sent them to fails in ttnn's copy (16x32 sharded -> interleaved)
    if (!p || p->mode != "BANDS") {
        out.gather = false;  // NAT7: no native plan fits: the route (last resort; empty: nothing fits at all)
        out.interleaved = route();
        return out;
    }
    out.gather = true;
    auto ovv = [&](const char* k, uint32_t d) {
        auto it = ov.find(k);
        return it == ov.end() ? d : it->second;
    };
    out.P = ovv("P", p->P);
    out.cs = ovv("cs", p->cs);
    out.ks = ovv("ks", p->ks);
    if (auto it = ov.find("S"); it != ov.end() && it->second) {
        out.s_force = it->second;
    }
    const uint32_t Mt = (M + th - 1) / th;
    uint32_t wmax = 0;
    for (const auto& s : w.live()) {
        wmax = std::max(wmax, s.w);
    }
    if (ov.count("ks") && out.ks > 1) {
        out.P = 1;
        out.cs = 1;
    } else if (ov.empty() && !force.has_value() && out.P == 1 && out.cs == 1 && out.ks == 1 && Mt == 1 &&
               w.Kt % 2 == 0 && wmax <= 2) {
        auto e2 = pl.bands().estimate5(M, 1, th, 1, 2, in_l1, out_l1);
        if (e2 && e2->th == th && e2->t_us < p->t_us) {
            out.ks = 2;
        }
    }
    auto pv = pl.bands().estimate5(M, out.P, th, out.cs, out.ks, true, out_sharded);
    out.variant = pv ? pv->v : BandsVariant{false, "onerect", false, std::nullopt};
    // R2D6 (DESIGN.md 2.67): a forced gather plan ("gather:P=..,cs=..,ks=..") whose shape cannot be built is refused
    // here, at planning (ValueError), not by the BANDS builder's TT_FATAL at program build (Galaxy 292363: gather:P=2
    // on 2880 x 4096 M 128 bs). The builder's own two conditions on the same shape5 call: a shape exists, and with
    // ks = 1 no band starts past the last row
    if (!ov.empty()) {
        Epilogue be;
        be.act = epi.act;
        be.odt = epi.odt;
        be.idt = epi.idt;
        be.bias = epi.bias;
        be.bdt = epi.bdt;
        const auto sh = bands::shape5(w, be, M, out.P, th, out.cs, out.ks, out.variant.l1b, cb_room);
        if (!sh || (out.ks == 1 && out.P > 1 && (out.P - 1) * sh->m_r > sh->Mt)) {
            throw std::invalid_argument("gather plan P=" + std::to_string(out.P) + ",cs=" + std::to_string(out.cs) +
                                        ",ks=" + std::to_string(out.ks) + " does not fit at M=" + std::to_string(M));
        }
    }
    // R2D5 (DESIGN.md 2.66): a GATHER variant priced with its senders forced runs with them (s_force)
    if (!out.s_force && out.variant.snd) {
        out.s_force = out.variant.snd;
    }
    return out;
}

MlpChoice mlp_price(
    const WeightLayout& gu, const WeightLayout& dn, uint32_t M, uint32_t th, bool in_l1, bool out_l1,
    std::optional<uint32_t> room) {
    CostEpi ea;
    ea.act = hw::act_variant(hw::act_key(std::string("swiglu")), Dt::BF16);
    const CostEpi eb;
    MlpChoice r;
    Planner pa(gu, ea, room), pb(dn, eb, room);
    const auto sA = pa.plan(M, th, std::monostate{}, in_l1, true).first;
    const auto sB = pb.plan(M, th, std::monostate{}, true, out_l1).first;
    r.split_us = sA.t_us + sB.t_us;
    const bool fusable = M <= 32 && gu.fidelity == dn.fidelity && !gu.out_perm && !dn.out_perm;
    if (!fusable) {
        return r;
    }
    const uint32_t total = room ? std::min(L1_BUDGET5, *room) : L1_BUDGET5;
    auto splits = [](const WeightLayout& w, uint32_t cs) {
        if (cs == 1) {
            return true;
        }
        const auto ss = bands::strip_set(w, cs);
        return ss.has_value() && ss->size() > w.live().size();
    };
    uint32_t wmax = 0;
    for (const auto& s : dn.strips) {
        wmax = std::max(wmax, s.w);
    }
    std::optional<double> best;
    for (double fb : ROOM_SPLITS) {
        for (uint32_t csA : {1u, 2u, 3u}) {
            for (uint32_t csB : {1u, 2u, 3u}) {
                if (!(splits(gu, csA) && splits(dn, csB))) {
                    continue;
                }
                const uint32_t rA = uint32_t(total * (1 - fb)), rB = uint32_t(total * fb);
                BandsPlanner ba(gu, ea, rA), bb(dn, eb, rB);
                std::optional<BandsCand> pA, pB;
                std::optional<bands::Shape5> shB;
                std::optional<Plan> plB;
                try {
                    pA = ba.estimate5(M, 1, th, csA, 1, in_l1, true);
                    pB = bb.estimate5(M, 1, th, csB, 1, true, out_l1);
                    Epilogue e;
                    shB = bands::shape5(dn, e, M, 1, th, csB, 1, std::nullopt, rB);
                    if (pB) {
                        BuildArgs a;
                        a.M = M;
                        a.P = 1;
                        a.th = th;
                        a.cs = csB;
                        a.ks = 1;
                        a.in_l1 = true;
                        a.out_l1 = out_l1;
                        a.swap = pB->v.swap;
                        a.act = pB->v.act;
                        a.compact = pB->v.compact;
                        a.l1b_kb = pB->v.l1b;
                        a.cb_room = rB;
                        plB = build(dn, eb, a);
                    }
                } catch (const std::exception&) {
                    continue;
                }
                if (!pA || !pB || !shB || pA->v.swap != pB->v.swap) {
                    continue;
                }
                const double ring_b = double(uint64_t(shB->D) * shB->kb * wmax * dn.tb);
                const double chunk =
                    plB ? double(uint64_t(std::min(plB->Ga, plB->NB)) * plB->m_r * plB->kb * plB->act_tb) : 16384.0;
                const double ahead =
                    plB ? double(std::max<uint32_t>(1, std::min({ACT_AHEAD, plB->nchunk, plB->Da / plB->Ga}))) : 1.0;
                uint32_t nw = 32 * csA;  // _writers
                if (const auto lay = bands::layout(gu, 1, csA, pA->v.compact)) {
                    nw = 0;
                    for (const auto& g : lay->groups) {
                        nw += g.cores.size();
                    }
                }
                const double x_us = xchg_cycles(nw, 10, double(th * 64), chunk, 10, double(pB->det.cores), true, ahead) /
                                    (1000.0 * pB->clk_r);
                double early = 0.0;  // _early_us
                {
                    const auto layA = bands::layout(gu, 1, csA, pA->v.compact);
                    const auto layB = bands::layout(dn, 1, csB, pB->v.compact);
                    if (layA && layB) {
                        std::set<Core> coresA;
                        for (const auto& g : layA->groups) {
                            coresA.insert(g.cores.begin(), g.cores.end());
                        }
                        std::map<uint32_t, uint64_t> per_bank;
                        for (const auto& g : layB->groups) {
                            if (coresA.contains(g.cores[0])) {
                                continue;
                            }
                            per_bank[g.strip.bank] +=
                                uint64_t(std::min(shB->D, shB->NB)) * shB->kb * g.strip.w * dn.tb;
                        }
                        uint64_t mx = 0;
                        for (const auto& [b, v] : per_bank) {
                            mx = std::max(mx, v);
                        }
                        early = double(mx) / (CH_GBPS * 1e3);
                    }
                }
                // chain_price
                const double tail_a = pA->end_r - pA->w_end_r;
                const double ovh_b = pB->t_us - pB->end_r;
                const double head_b = std::max(0.0, pB->w_end_r - pB->t_bank_r);
                const double core_b = double(uint64_t(dn.Kt) * wmax * dn.tb);
                const double cover = (core_b && pB->t_bank_r > 0) ? ring_b / (core_b / pB->t_bank_r) : 0.0;
                const double idle = std::max(0.0, tail_a + x_us - cover);
                const double fused = pA->t_us + early + pB->t_us - tail_a - ovh_b - head_b + idle;
                if (!best || fused < *best) {
                    best = fused;
                    r.fused_us = fused;
                    r.csA = csA;
                    r.csB = csB;
                    r.roomA = rA;
                    r.roomB = rB;
                    r.vA = pA->v;
                    r.vB = pB->v;
                }
            }
        }
    }
    return r;
}

}  // namespace ttnn::experimental::prim::automatmul::cost
