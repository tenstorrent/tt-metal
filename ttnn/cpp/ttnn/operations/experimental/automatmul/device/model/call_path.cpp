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
#include <limits>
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

#include "../amm_hw.hpp"
#include "../bands/bands_geometry.hpp"
#include "clock.hpp"
#include "cost_bands_internal.hpp"
#include "noc.hpp"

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

namespace {
CallPlan plan_call_route(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1);

// NAT29 HB0 (DESIGN.md 2.115): the planned call's 2D chunks re-priced with block 0 in two half-depth parts where the
// kernels support it (cost2d::hb0_ok); a chunk takes it when it prices lower. After every route and plan decision, so
// it moves no plan: the chosen configuration gets the faster block 0 (the search prices without it)
void hb0_pass(CallPlan& c, const WeightLayout& w, const CostEpi& epi, bool in_l1, bool out_l1) {
    // (the kernels' scope beyond cost2d::hb0_ok's: one dense activation, no two-tensor input, column window, transpose,
    // addcmul or output chunks)
    if (c.plan.mode != "2D" || c.half32 || epi.kspl || epi.coff || epi.tra || epi.tern || epi.ochunk) {
        return;
    }
    const cost2d::Io io{!in_l1, !out_l1, 0, 0, 0, true, 0};
    const std::string dt = dtype_name(w), fid = fid_name(w.fidelity);
    const double act = hw::act_cyc_arg(c.act_after ? std::nullopt : epi.act);
    double gain = 0.0;
    int n = 0;
    for (auto& ch : c.plan.chunks) {
        if (!cost2d::hb0_ok(ch.cfg, io, w.Kt)) {
            continue;
        }
        const cost2d::Hb0Scope scope;
        auto [t, tm] = cost2d::estimate(ch.Mt, w.Kt, ch.Nt, dt, fid, ch.cfg, io, w.tb, 0.0, act);
        if (tm.hb0 && t < ch.t_us) {
            gain += ch.t_us - t;
            ch.t_us = t;
            ch.terms = tm;
            ch.cfg.hb0 = true;
            ++n;
        }
    }
    c.plan.t_us -= gain;
    if (n > 0) {  // USE2: reported (last_info()["terms"]): the chunks with block 0 in two parts
        c.plan.terms.emplace_back("hb0", double(n));
    }
}
}  // namespace

CallPlan plan_call(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1) {
    CallPlan c = plan_call_route(w, epi, cb_room, M, th, force, in_l1, out_l1);
    hb0_pass(c, w, epi, in_l1, out_l1);
    return c;
}

namespace {
CallPlan plan_call_route(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1) {
    if (epi.rm) {
        // NAT13 (DESIGN.md "Row-major output"; nothing slower than the head's route): the tiled route (the best plan of
        // any family, then to_layout) is planned first; the native 1D / 2D row-major walk is bounded by its price, so
        // only a cheaper row-major plan is priced in full. A tie keeps the native one (no op after the call).
        // NAT17: a forced plan runs its family's row-major program (as a forced plan always fuses a UNARY op): the
        // tiled route only where that family has no row-major plan (QB2 293494: forced 1D ragged took the tiled route)
        if (!std::holds_alternative<std::monostate>(force)) {
            try {
                CostEpi e = epi;
                e.half32 = false;
                Planner pl(w, e, cb_room);
                return CallPlan{pl.plan(M, th, force, in_l1, out_l1).first, false, false};
            } catch (const std::invalid_argument&) {
            }
        }
        // NAT19 (NAT17-2, planning time): the native walk first, unbounded, then the tiled route bounded by its price
        // less the to_layout (only a tiled plan that wins is priced in full). The pick is unchanged: native when
        // N <= (T + after) (1 + 1e-12), as before (the branch and bound is exact below its bound). The bounded tiled
        // walk is skipped (unbounded) where the planner's kept rule can override a BANDS pick by a 2D plan regardless of
        // its price, and for a UNARY activation (plan_call's two routes)
        const uint32_t out_N = hw::is_pair(epi.act) ? w.N / 2 : w.N;
        // NAT21: to_layout's price at the clock of the plan it follows: the native plan's here (the bound; the tiled
        // plan's own below)
        const uint32_t cores_all = w.gx * w.gy;
        double after = rm_after_us(M, out_N, epi.odt, cores_all, clk::F_MAX);
        std::optional<CallPlan> native;
        try {
            CostEpi e = epi;
            e.half32 = false;
            Planner pl(w, e, cb_room);
            native = CallPlan{pl.plan(M, th, force, in_l1, out_l1).first, false, false};
        } catch (const std::invalid_argument&) {  // (no row-major plan at all)
        }
        CostEpi et = epi;
        et.rm = false;
        const uint32_t mt32 = (M + 31) / 32;
        const bool kept_rule = M > 32 && mt32 <= w.gy && w.Nt <= w.gx;
        const bool unary2 = et.act && et.act->op == "UNARY";
        std::optional<CallPlan> tiled;
        try {
            if (native && !kept_rule && !unary2) {
                tiled = plan_call_one(w, et, cb_room, M, th, force, in_l1, out_l1,
                                      native->plan.t_us / (1.0 + 1e-12) - after);
            } else {
                tiled = plan_call_route(w, et, cb_room, M, th, force, in_l1, out_l1);
            }
        } catch (const std::invalid_argument&) {  // (no tiled plan under the bound, or none at all)
        }
        if (tiled) {
            after = rm_after_us(M, out_N, epi.odt, cores_all, plan_clock(tiled->plan));
        }
        if (native && (!tiled || native->plan.t_us <= (tiled->plan.t_us + after) * (1.0 + 1e-12))) {
            return *native;
        }
        if (!tiled) {
            throw std::invalid_argument("no feasible plan");
        }
        tiled->rm_tiled = true;
        return *tiled;
    }
    if (epi.act && epi.act->op == "UNARY" && !epi.rm && th == 32 && w.tw == 32 && !epi.tern &&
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
        if (unf && unf->plan.t_us + unary_after_us(*epi.act, M, out_N, epi.odt, w.gx * w.gy, plan_clock(unf->plan)) <
                       fused.plan.t_us) {
            unf->act_after = true;
            return *unf;
        }
        return fused;
    }
    return plan_call_one(w, epi, cb_room, M, th, force, in_l1, out_l1);
}
}  // namespace

double plan_clock(const PlanC& p) {
    for (const char* n : {"f", "chunk0.f", "clk"}) {
        for (const auto& [k, v] : p.terms) {
            if (k == n && v >= clk::F_MIN && v <= clk::F_MAX) {
                return v;
            }
        }
    }
    return clk::price_clock();
}

namespace {
// pack_untilize_block's untilize of n tiles (bf16, block_ct_dim 8), AICLK cycles: TL_U_INIT + n TL_U_TILE. Measured:
// Galaxy 296287 ttnn.to_layout zones, per core TRISC_2 end less NCRISC (reader) end, the same on all 64 cores to +-6:
// 128 tiles 10696-10708 (m2048), 64 tiles 5548-5557 (dt_up): 80.4 a tile, 406 the call
constexpr double TL_U_INIT = 406.0, TL_U_TILE = 80.4;
// a lone DRAM page's round trip (us; L_PAGE_DRAM of cost1d / cost2d), a page read's issue (astream_out's
// C_PG_ISSUE_DRAM), a page write's issue and an acked DRAM write's round trip (cost2d C_WPG / RTT_W_DRAM_CYC)
constexpr double TL_L_PAGE_US = 0.43, TL_C_RD = 34.2, TL_C_WPG = 48.0, TL_RTT_W = 389.0;
// dispatch.hpp DISP_ONE_CYC's notify (770) and launch (280) parts (TRC, DESIGN 2.18)
constexpr double TL_GAP_CYC = 770.0 + 280.0;
}  // namespace

double rm_after_us(uint32_t M, uint32_t out_N, Dt odt, uint32_t cores, double f_ghz) {
    const double ob = double(hw::dt_tile_bytes(odt, 32)) / 1024.0;  // bytes per datum
    const double tile_b = 1024.0 * ob;
    const int64_t wt = (int64_t(out_N) + 31) / 32, ht = (int64_t(M) + 31) / 32;
    const int64_t nc = std::max<int64_t>(1, cores);
    const bool aligned = M % 32 == 0 && out_N % 32 == 0;
    int64_t units = ht, tpc = wt;  // work units and tiles per unit (main split: whole tile rows)
    if (aligned && ht == 1 && wt > 1) {  // build_column_parallel (split_work_to_cores over the tiles)
        units = std::min(nc, wt);
        tpc = (wt + units - 1) / units;
    } else if (aligned && wt > 1 && ht < nc) {  // build_2d_column when choose_2d_ncol >= 2
        int64_t ncol = 1;
        for (int64_t d = 2; d <= std::min(nc / ht, wt); ++d) {
            if (wt % d == 0) {
                ncol = d;
            }
        }
        if (ncol >= 2) {
            units = ht * ncol;
            tpc = wt / ncol;
        }
    }
    const int64_t used = std::min(nc, units), per_core = (units + used - 1) / used;
    // one core's chain outside the shared DRAM: the first page's round trip, its untilize, the last write's ack; and
    // its own issue (the reader's page issues, the writer's 32 row writes). The DRAM part: the cores' phases drift apart
    // (Galaxy 296287 to_layout zones: reads end 8-73 k cycles apart, writes start as each core's untilize ends), so the
    // reads' doors, the writes' doors and the channel's bytes (reads and writes on one GDDR channel) bind as totals
    const double chunk = double(tpc) * 32.0 * ob;
    const double rd_door = double(units * tpc) / 8.0 * noc::door_read_cycles(tile_b, f_ghz, 4);
    const double wr_door = double(units * 32) / 8.0 * noc::wr_door_cyc(chunk);
    const double chan = 2.0 * double(units * tpc) * tile_b / 8.0 / noc::ch_bclk(f_ghz);
    const double own = double(per_core) * (double(tpc) * TL_C_RD + 32.0 * TL_C_WPG);
    const double un = TL_U_INIT + double(tpc) * TL_U_TILE;
    const double cyc = TL_L_PAGE_US * f_ghz * 1e3 + double(per_core) * un + TL_RTT_W +
                       std::max({own, rd_door, wr_door, chan});
    // the launch between the two programs: the previous program's done notify and this one's launch message (dispatch
    // TRC: notify 770 + launch 280 dispatch-core cycles; its configuration and binaries go out while the matmul runs)
    return (cyc + TL_GAP_CYC) / (f_ghz * 1e3);
}

double unary_after_us(const ActKey& key, uint32_t M, uint32_t out_N, Dt odt, uint32_t cores, double f_ghz) {
    const auto c = hw::unary_cycles(key);
    const double tiles = std::ceil(double(M) / 32.0) * std::ceil(double(out_N) / 32.0);
    const double per_core = std::ceil(tiles / double(std::max<uint32_t>(1, cores)));
    const double comp_us = (per_core * (c.tile + C::C_COPY + C::C_PACK_BF16) + c.call) / (f_ghz * 1e3);
    const double ob = double(hw::dt_tile_bytes(odt, 32)) / 1024.0;
    const double bytes_us = 2.0 * double(M) * double(out_N) * ob / (CONV_GBPS * 1e3);
    return CONV_FIXED_US + std::max(comp_us, bytes_us);
}

CallPlan plan_call_one(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1, std::optional<double> bound) {
    CostEpi e = epi;
    e.half32 = false;
    std::optional<CallPlan> r0;
    try {
        Planner pl(w, e, cb_room);
        pl.bound0 = bound;
        r0 = CallPlan{pl.plan(M, th, force, in_l1, out_l1).first, false};
    } catch (const std::invalid_argument&) {
        if (!bound) {
            throw;
        }
    }
    // (the half-tile view reads / writes the top or bottom 16 rows of a 32-row tile as contiguous bytes: bf16 / fp32
    // only; a block-float tile keeps its exponents apart from its mantissas)
    // (a fused bias needs 32-row tiles: its bias CB holds 32-row bf16 tiles)
    const bool half_ok = epi.idt == Dt::BF16 && (epi.odt == Dt::BF16 || epi.odt == Dt::FP32) && !epi.bias && !w.il &&
                         !epi.tra && !epi.coff && !w.subdev && !epi.rm && !epi.tern &&  // (NAT-4, NAT12b, GCL5)
                         !epi.kspl;  // (GCL4: a two-tensor input, 2D only)
    if (std::holds_alternative<std::monostate>(force) && th == 32 && M <= 16 && half_ok) {
        CostEpi e16 = epi;
        e16.half32 = true;
        Planner pl16(w, e16, cb_room);
        pl16.bound0 = bound;  // (NAT19: the row-major call's bounded tiled route; nullopt otherwise)
        try {
            auto p16 = pl16.plan(M, 16, std::monostate{}, in_l1, out_l1).first;
            // TINY12 (DESIGN.md 2.97): two BANDS plans compare at their BANDS-scope prices, else the cross-mode ones
            const bool bb = r0 && p16.mode == "BANDS" && r0->plan.mode == "BANDS";
            if (!r0 || (bb ? bands_price(p16) < bands_price(r0->plan) : p16.t_us < r0->plan.t_us)) {
                r0 = CallPlan{p16, true};
            }
        } catch (const std::invalid_argument&) {
            if (!bound) {
                throw;
            }
        }
    }
    if (!r0) {
        throw std::invalid_argument("no feasible plan under the bound");
    }
    return *r0;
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
    // through the writers' TensorAccessor); 32-row tiles only (2D's)
    auto native2d = [&]() -> std::optional<PlanC> {
        if (th != 32) {
            return std::nullopt;
        }
        return in_sharded ? pl.plan2d_sharded(M, out_l1, in_mh, in_kw) : pl.plan2d(M, in_l1, out_l1, std::nullopt);
    };
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul: the native 2D plan only (no GATHER, no conversion route)
    // GCL4 (two-tensor input): likewise (automatmul's in0 sender reads the two interleaved tensors)
    if (epi.tern || epi.kspl) {
        auto pn = native2d();
        if (!pn || in_sharded || (force.has_value() && *force != "2D") || !ov.empty()) {
            throw std::invalid_argument(std::string(epi.tern ? "the fused addcmul" : "a two-tensor input") +
                                        " runs in the native 2D plan only (interleaved input, 32-row tiles; no other "
                                        "plan forced)");
        }
        out.interleaved = pn;
        out.native2d = true;
        return out;
    }
    if (force_2d) {
        if (auto pn = native2d()) {
            out.interleaved = pn;
            out.native2d = true;
            return out;
        }
    } else {
        Force f = std::string("BANDS");  // _l1s.matmul: w.plan(M, force=plan if plan is not None else "BANDS")
        if (force.has_value()) {
            f = std::all_of(force->begin(), force->end(), [](unsigned char c) { return std::isdigit(c) != 0; }) &&
                        !force->empty()
                    ? Force(uint32_t(std::stoul(*force)))
                    : Force(*force);
        }
        if (!force.has_value() && !gather_asked && M > BANDS_MAX_M) {
            p.reset();  // FIX-2: BANDS is priced only up to BANDS_MAX_M unless asked for (as the interleaved planner)
        } else {
            try {
                p = pl.plan(M, th, f, in_l1, out_l1).first;
            } catch (const std::invalid_argument&) {
                p.reset();
            }
        }
        if (!force.has_value() && ov.empty() && (M > 32 || w.il)) {
            // NAT: the native 2D plan against GATHER; the conversion route only where no 2D plan fits (a weight read
            // tile by tile has no GATHER: at any M)
            if (auto pn = native2d()) {
                if (epi.bias && hw::is_pair(epi.act)) {  // NAT: the 2D plan adds a bias after the call only with SwiGLU
                    pn->t_us += bias_add_us(M, hw::is_pair(epi.act) ? w.n_half : w.N, epi.odt);
                }
                if (!p || pn->t_us < p->t_us) {
                    out.interleaved = pn;
                    out.native2d = true;
                    return out;
                }
            } else if (auto pi = pl.plan(M, th, std::monostate{}, in_l1, out_l1).first; pi.mode != "BANDS") {
                const uint32_t out_N = hw::is_pair(epi.act) ? w.n_half : w.N;
                // (bytes per element of the activation / output dtype: a tile's bytes / 1024)
                const double ib = double(hw::dt_tile_bytes(epi.idt, 32)) / 1024.0, ob = double(hw::dt_tile_bytes(epi.odt, 32)) / 1024.0;
                const double t_conv = conversion_us(in_sharded ? double(uint64_t(M) * w.K) * ib : 0.0,
                                                    out_sharded ? double(uint64_t(M) * out_N) * ob : 0.0);
                if (!p || pi.t_us + t_conv < p->t_us) {
                    p = pi;
                }
            }
        }
    }
    // NAT15 (DESIGN.md 2.75): block-float outputs in th < 32 tiles run GATHER again: l1s_astream.cpp reads each tile
    // from its 64 B CB slot (AMM_OUT_DSTRIDE) since tcheda/automatmul-nat15h (exabox 293725 QB2: right on 4 dies, race
    // clean); the conversion route the head hotfix sent them to fails in ttnn's copy (16x32 sharded -> interleaved)
    if (!p || p->mode != "BANDS") {
        out.gather = false;
        out.interleaved = p;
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
        if (e2 && e2->th == th && e2->t_us < bands_price(*p)) {  // (TINY12: BANDS vs BANDS, the BANDS scope's)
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
    // TINY12 (DESIGN.md 2.97): the fused chain is priced from estimate5 (the BANDS scope), so the split at the same
    // pricing (a BANDS pick's t_bands; a 1D / 2D pick's own price)
    r.split_us = bands_price(sA) + bands_price(sB);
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
