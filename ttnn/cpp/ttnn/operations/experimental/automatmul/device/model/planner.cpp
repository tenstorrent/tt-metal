// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The planner's walk over the modes (planner.hpp: the order, the branch and bound, TIE, the mode rules). Times are us
// at each candidate's own solved clock; where the lower bound is valid the pick equals exhaustive search's
// (planner.hpp). DESIGN §2.0, §2.1.

#include "planner.hpp"

#pragma STDC FP_CONTRACT OFF

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>

#include <tt_stl/assert.hpp>

#include "../amm_debug.hpp"
#include "../amm_guard.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "call_path.hpp"
#include "clock.hpp"
#include "plan_pool.hpp"
#include "../bands/bands_geometry.hpp"
#include "../rows/rows_program.hpp"
#include "cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();

using plan_pool::plan_threads;

// R2D (DESIGN 2.49): an in-place interleaved weight's natural-order read planned beside its strips for an L1-sharded
// output. R2D3 (DESIGN 2.62): on by default (no pick of the 830 runs moves: the strips' price has no output-link term,
// so the il read wins only with 2D_OWL1); debug hook 2D_NATW ("0": off, A / B only). Read once per debug::set
// generation, per thread.
bool natw_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_NATW", "") != "0";
        gen = g;
    }
    return on;
}
// NAT21: debug hook 2D_NATW=force: wherever the natural-order read is planned, take it whenever it has a plan, not only
// when it prices lower (the offline door audits' natw cases, scratchpad/nat21/krn/cases_natw.txt; A / B only)
bool natw_forced() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_NATW", "") == "force";
        gen = g;
    }
    return on;
}
// L1 bytes the 2D / 1D / ROWS circular buffers may use per core (the call's free CB room caps it further). Measured:
// CAT L1-3, CB integrity verified at 512-1400 KB on all 110 cores. DESIGN §1.5, §2.3 "Budget 1400 KB".
constexpr uint32_t L1_CB_BUDGET_2D = 1400 * 1024;

PlanC from_bands(const BandsCand& c) {
    PlanC p;
    p.mode = "BANDS";
    p.t_us = c.t_us;
    p.tile_h = c.th;
    p.Mt = c.Mt;
    p.blocks = 1;
    p.P = c.P;
    p.cs = c.cs;
    p.ks = c.ks;
    p.variant = c.v;
    // USE2: estimate_plan's detail (us unless noted; clk GHz, busy_cyc busy core-cycles, *_bytes bytes)
    const auto& d = c.det;
    p.terms = {{"clk", d.clk},          {"t_bank", d.t_bank},     {"t_link", d.t_link},         {"act_end", d.act_end},
               {"w_end", d.w_end},      {"comp_end", d.comp_end}, {"t_w", d.t_w},               {"wr_delay", d.wr_delay},
               {"end", d.end},          {"busy_cyc", d.busy_cyc}, {"cores", double(d.cores)},   {"dram_bytes", d.dram_bytes},
               {"noc_bytes", d.noc_bytes}, {"replay10", d.replay10}, {"tiny_cyc", d.tiny_cyc}, {"tiny_kcyc", d.tiny_kcyc}, {"tiny_mv", d.tiny_mv}};
    return p;
}

bool same_plan(const PlanC& a, const PlanC& b) {
    if (a.mode != b.mode || a.t_us != b.t_us || a.chunks.size() != b.chunks.size()) {
        return false;
    }
    for (size_t i = 0; i < a.chunks.size(); ++i) {
        if (a.chunks[i].t_us != b.chunks[i].t_us || a.chunks[i].mt0 != b.chunks[i].mt0 || a.chunks[i].nt0 != b.chunks[i].nt0) {
            return false;
        }
    }
    return true;
}

// TINY12 (DESIGN.md 2.97): a BANDS plan chosen in the BANDS scope (its price there kept as t_bands) re-priced outside it
// for the comparison against the other modes, where hw::bands_xreprice(its tile height) (th-row tiles): the same plan
// (P, cs, ks, variant) built afresh, its price and terms replaced. th: the call's (as the walk's builds)
// TINY15 (DESIGN.md 2.97 TINY15): debug hook XP_KEEP=1: no re-price (the BANDS-scope price crosses), A / B only
void cross_price(PlanC& c, BandsPlanner& bp, uint32_t M, std::optional<uint32_t> th, bool in_l1, bool out_l1) {
    c.t_bands = c.t_us;
    if (!hw::bands_scoped() || !hw::bands_xreprice(c.tile_h) || !c.variant || debug::get_or("XP_KEEP", "0") == "1") {
        return;
    }
    const auto r = bp.reprice5(M, c.P, th, c.cs, c.ks, in_l1, out_l1, *c.variant);
    if (!r) {
        return;  // (not reached: the plan built in the scope)
    }
    BandsCand b;
    b.t_us = r->first;
    b.det = r->second;
    b.v = *c.variant;
    b.th = c.tile_h;
    b.Mt = c.Mt;
    b.P = c.P;
    b.cs = c.cs;
    b.ks = c.ks;
    const double tb = c.t_bands;
    c = from_bands(b);
    c.t_bands = tb;
}
}  // namespace

void add_terms(std::vector<std::pair<std::string, double>>& out, const cost2d::Terms& t, const std::string& prefix) {
    for (const auto& [n, v] : std::initializer_list<std::pair<const char*, double>>{
             {"f", t.f}, {"rho", t.rho}, {"fill", t.fill}, {"compute", t.compute}, {"exp_in0", t.exp_in0},
             {"exp_in1", t.exp_in1}, {"out_tail", t.out_tail}, {"busy", t.busy}, {"period", t.period},
             {"cores", double(t.cores)}, {"nb", double(t.nb)}, {"disp", t.disp.disp}, {"replay10", t.disp.replay10}}) {
        out.emplace_back(prefix + n, v);
    }
}

void add_terms(std::vector<std::pair<std::string, double>>& out, const cost1d::Terms& t) {
    for (const auto& [n, v] : std::initializer_list<std::pair<const char*, double>>{
             {"f", t.f}, {"fill", t.fill}, {"compute", t.compute}, {"reload", t.reload}, {"blk_c", t.blk_c},
             {"blk_in0_rd", t.blk_in0_rd}, {"blk_in0_mc", t.blk_in0_mc}, {"blk_in1_rd", t.blk_in1_rd},
             {"exp_in0", t.exp_in0}, {"exp_in1", t.exp_in1}, {"out_w", t.out_w}, {"out_tail", t.out_tail},
             {"cyc", t.cyc}, {"busy", t.busy}, {"cores", double(t.cores)}, {"nb", double(t.nb)}}) {
        out.emplace_back(n, v);
    }
    if (t.disp) {
        out.emplace_back("disp", t.disp->disp);
        out.emplace_back("replay10", t.disp->replay10);
    }
}

Planner::Planner(const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room) :
    w_(w), epi_(epi), cb_room_(cb_room), bp_(w, epi, cb_room) {}

std::optional<PlanC> Planner::plan2d(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound) {
    const auto key = std::make_tuple(M, in_l1, out_l1);
    auto it = plans2d_.find(key);
    if (it == plans2d_.end()) {
        const auto p = plan2d_kw(M, in_l1, out_l1, bound, false, 0, 0);
        if (!p && bound) {
            return std::nullopt;  // nothing under the bound (not cached)
        }
        it = plans2d_.emplace(key, p).first;
    }
    const auto& p = it->second;
    if (!p || !bound || p->t_us < *bound) {
        return p;
    }
    return std::nullopt;
}

std::optional<PlanC> Planner::plan2d_sharded(uint32_t M, bool out_l1, uint32_t in_mh, uint32_t in_kw) {
    const auto key = std::make_tuple(M, out_l1, in_mh, in_kw);
    auto it = plans2d_sh_.find(key);
    if (it == plans2d_sh_.end()) {
        it = plans2d_sh_.emplace(key, plan2d_kw(M, true, out_l1, std::nullopt, true, in_mh, in_kw)).first;
    }
    return it->second;
}

// _mm2d._cand_kw() + AutoMatmulWeight.epi_kw: the 2D families' candidate filters and output pricing for this weight and
// epilogue (plan2d_kw and NWT R1's plan_sparse)
cost2d::CandKw Planner::cand_kw(bool tt_only) const {
    cost2d::CandKw kw;  // _mm2d._cand_kw(): both orientations, up to 2 output blocks per core
    // KRN RD1_SPLIT (study): the transposed program reads its weight on NoC1: not offered. FAB (DESIGN.md 2.41 item 4):
    // under the fabric bit it is offered with its weight reads split to <= 1 KiB (priced in cost2d In1Pre)
    kw.tr = !rd1_split() || rd1_tr_reorient() || fabric_bit();
    // HANG2 (DESIGN.md 2.108): the interleaved output blocks offered again, PF's NOB_MAX 2 / NOBW_MAX 3. Off since exabox
    // 237696 for PF-7's wedge: acked output writes inside the K loop next to long strip reads (the response-VC lock), which
    // the posted writers + fence (KRN, 2.41) remove; Galaxy 299557 / 299645: race clean, ABBA new <= old <= tt
    kw.nob = 2;
    kw.nobw = 3;
    // debug hook 2D_NOB=m[:w[:min]]: up to m output blocks along M, w along N, at least min in all (1: off, the planner
    // before NOB1; 2:1:2 = PF's nob-2 plan)
    if (const auto h = debug::get("2D_NOB")) {
        std::vector<uint32_t> v;
        size_t a = 0;
        while (a <= h->size()) {
            const size_t b = std::min(h->find(':', a), h->size());
            v.push_back(uint32_t(std::stoul(h->substr(a, b - a))));
            a = b + 1;
        }
        kw.nob = v.at(0);
        kw.nobw = v.size() > 1 ? v[1] : 1;
        kw.nob_min = v.size() > 2 ? v[2] : 1;
    }
    {  // ISR-7: the DRAM output's write routes need the die's columns and the output column permutation
        const auto g = cost::geometry(w_);
        kw.out_px.assign(g.phys_x.begin(), g.phys_x.begin() + std::min<size_t>(g.phys_x.size(), w_.gx));
        kw.out_perm = w_.out_perm;
        kw.dst16 = !hw::dst_fp32(w_.dst_fp32, epi_.fp32_out());
    }
    // NAT8 (DESIGN §2.73): a 32x16-tile weight's output tiles are [32, 16]: half a 32x32 tile's bytes per output page
    // (every 2048 x oscale of the 2D price is an output page's bytes)
    const double osc = hw::out_scale(epi_.act, epi_.odt) * double(w_.tw) / 32.0;  // AutoMatmulWeight.epi_kw
    if (hw::is_pair(epi_.act) || osc != 1.0) {
        kw.pair = hw::is_pair(epi_.act);
        kw.oscale = osc;
        kw.ocb = uint32_t(2048 * osc);
    }
    kw.atb = hw::dt_tile_bytes(epi_.idt, 32);  // the activation's bytes per page (NAT)
    kw.tt_only = tt_only;
    kw.bias = epi_.bias && (!hw::is_pair(epi_.act) || debug::get_or("SWIGLU_BIAS", "") != "0");
    if (kw.bias) {  // HANG2: build_mm2d_program takes a fused bias with one output block per core only (TT_FATAL)
        kw.nob = kw.nobw = kw.nob_min = 1;
    }
    // (GCL4 debug hook 2D_TR=0: no transposed grid, the F22 A / B)
    if (debug::get("2D_TR") == std::optional<std::string>("0")) {
        kw.tr = false;
    }
    kw.bias_tb = hw::dt_tile_bytes(epi_.bdt, 32) * w_.tw / 32;  // (NAT8: a bias in the output's [32, tw] tiles)
    kw.il = w_.il;    // NAT: the weight read tile by tile (tt-metal's in1 read)
    kw.trb = w_.trb;  // NAT: [N, K]: transposed tiles (matmul_block, no row loop)
    kw.mmb = w_.ttr && w_.tr_tiles();  // NWT R2: transposed-tile storage: matmul_block, whole subblocks
    // NAT8 (DESIGN §2.73): 32x16 weight tiles: matmul_block (mm_fast.h's row MOP is 32x32-only), whole subblocks, the
    // pair priced on the in1 32x16 MOP (cost2d mm_pair_cycles tw)
    kw.tw = w_.tw;
    kw.mmb = kw.mmb || w_.tw != 32;
    kw.bpb = w_.bpb;  // NAT-14
    kw.l1b = w_.l1_banks;  // NAT-4: an L1 weight (its banks' serving)
    kw.l1bps = w_.l1_shard_cores.empty() ? 0 : w_.l1_bps;  // NWT-3: the in-place batched weight
    kw.l1_bank_core = &w_.l1_bank_core;  // NWT-3: the L1 streams' link loads
    kw.phys_x = &w_.phys_x;
    kw.gx = w_.gx;
    kw.l1_cores = &w_.l1_shard_cores;  // PV: the INPLACE cores' positions
    kw.l1wil = w_.l1_il;
    kw.l1shr = w_.l1_shr;
    kw.l1shc = w_.l1_shc;
    kw.tra = epi_.tra;     // NAT-4: transpose_a (tt sender, the in0 transpose pass)
    kw.ochunk = epi_.ochunk;  // GCL4 (C8)
    // NOB1 (DESIGN.md 2.110): no interleaved output blocks where build_mm2d_program refuses them: transpose_a (nob runs
    // automatmul's in0 sender, transpose_a needs tt-metal's) and output chunks (one output block per core); as the bias
    if (kw.tra || kw.ochunk) {
        kw.nob = kw.nobw = kw.nob_min = 1;
    }
    if (epi_.rm) {  // NAT12b: a row-major output: one output block per core, whole subblocks (pack_untilize_dest)
        kw.nob = kw.nob_min = kw.nobw = 1;
        kw.rem = false;
        kw.rm = true;
    }
    kw.kspl = epi_.kspl;  // GCL4 (two-tensor input): automatmul's in0 sender, K blocks inside one tensor
    if (epi_.tern) {       // GCL5 (C9): 2D applies the fused addcmul in its kernels (no activation with it, as tt-metal)
        kw.tern = epi_.tern;
        kw.ta_tb = hw::dt_tile_bytes(epi_.tadt, 32);
        kw.tbb = hw::dt_tile_bytes(epi_.tbdt, 32);
        kw.tern_s1 = epi_.tern_s1;
    }
    return kw;
}

// NWT R1 (DESIGN.md 2.43 R1): sparse_matmul's plan on the batched mode's program shape (cost2d::plan_sparse). The weight
// is [E, K, N] (w_.batch = E). nullopt where no configuration fits.
std::optional<PlanC> Planner::plan_sparse(uint32_t M, const cost2d::SparseShape& sp, bool in_l1, bool out_l1) {
    const uint32_t th = sp.th ? sp.th : 32;  // SPM2: tt-metal's tiny tiles (the activation's tile height)
    const uint32_t Mt = (M + th - 1) / th;
    cost2d::CandKw kw = cand_kw(false);
    kw.nob = kw.nobw = kw.nob_min = 1;  // HANG2: sparse keeps one output block per core (as before; nob untested there)
    kw.dst16 = false;  // SPM: build_sparse_program's compute always accumulates in an fp32 Dst
    if (th != 32) {    // SPM2: th-row activation and output pages (64 B-aligned CB slots, build_sparse_program)
        kw.atb = (hw::dt_tile_bytes(epi_.idt, th) + 63) / 64 * 64;
        kw.ocb = (hw::out_tile_bytes(th, epi_.odt) + 63) / 64 * 64;
    }
    const uint32_t budget = cb_room_ ? std::min(L1_CB_BUDGET_2D, *cb_room_) : L1_CB_BUDGET_2D;
    const auto b = cost2d::plan_sparse(Mt, w_.Kt, w_.Nt, sp, dtype_name(w_), fid_name(w_.fidelity),
                                       cost2d::Io{!in_l1, !out_l1, 0, 0}, {w_.gx, w_.gy}, budget, w_.tb,
                                       hw::act_cyc_arg(epi_.act), kw);
    if (!b) {
        return std::nullopt;
    }
    PlanC q;
    q.mode = "2D";
    q.t_us = b->first;
    q.tile_h = th;
    q.Mt = Mt;
    q.blocks = 1;
    q.P = 0;
    q.chunks = {b->second};
    return q;
}

std::optional<PlanC> Planner::plan2d_kw(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, bool tt_only,
                                        uint32_t in_mh, uint32_t in_kw) {
    {
        const uint32_t Mt = (M + 31) / 32;
        cost2d::CandKw kw = cand_kw(tt_only);
        const uint32_t budget = cb_room_ ? std::min(L1_CB_BUDGET_2D, *cb_room_) : L1_CB_BUDGET_2D;
        const std::string dt = dtype_name(w_), fid = fid_name(w_.fidelity);
        if (epi_.ochunk && w_.out_perm && !w_.il && !w_.trb) {
            // GCL4 (C8): output chunks need natural output columns: an in-place interleaved weight read in natural
            // order (R2D's natw: the il read, no output permutation)
            cost2d::CandKw kn = kw;
            kn.il = true;
            kn.out_perm = 0;
            auto rn = cost2d::plan(w_.Kt * 32, w_.Nt * 32, Mt * 32, dt, fid,
                                   cost2d::Io{!in_l1, !out_l1, in_mh, in_kw, out_sg, true, in_sg}, {w_.gx, w_.gy},
                                   budget, w_.tb, bound, hw::act_cycles(epi_.act, 0), 1, kn);
            if (!rn) {
                return std::nullopt;
            }
            PlanC q;
            q.mode = "2D";
            q.t_us = rn->first;
            q.tile_h = 32;
            q.Mt = Mt;
            q.blocks = rn->second.size();
            q.P = 0;
            for (auto& ch : rn->second) {
                ch.cfg.natw = true;
            }
            q.chunks = rn->second;
            for (size_t i = 0; i < q.chunks.size(); ++i) {
                add_terms(q.terms, q.chunks[i].terms, q.chunks.size() == 1 ? "" : "chunk" + std::to_string(i) + ".");
            }
            return q;
        }
        if (w_.batch > 1 && epi_.ochunk) {
            return std::nullopt;  // (GCL4 C8: one weight only)
        }
        if (w_.batch > 1) {  // NAT round 3: a batched weight [B, K, N]: the batched mode (every core its own sender)
            const auto b = cost2d::plan_batched(Mt, w_.Kt, w_.Nt, w_.batch, dt, fid, cost2d::Io{!in_l1, !out_l1, in_mh, in_kw, out_sg, true, in_sg},
                                                {w_.gx, w_.gy}, budget, w_.tb, hw::act_cyc_arg(epi_.act), kw);
            if (!b) {
                return std::nullopt;
            }
            PlanC q;
            q.mode = "2D";
            q.t_us = b->first;
            q.tile_h = 32;
            q.Mt = Mt;
            q.blocks = 1;
            q.P = 0;
            q.chunks = {b->second};
            add_terms(q.terms, b->second.terms);  // USE2
            return q;
        }
        // NAT8 (DESIGN §2.73): a [32, 16] output tile's epilogue covers Dst faces 0-1 (act_half's 16-row form; the
        // program's act_defines, mm2d_program.cpp); N counted in the weight's tiles (w_.Nt of 32 x tw)
        const uint32_t ahalf = w_.tw == 32 ? 0 : hw::act_half_t16(epi_.act);
        std::optional<std::pair<double, std::vector<cost2d::Chunk>>> r, rn;
        auto strips = [&] {
            r = cost2d::plan(w_.Kt * 32, w_.Nt * 32, Mt * 32, dt, fid, cost2d::Io{!in_l1, !out_l1, in_mh, in_kw, out_sg, true, in_sg},
                             {w_.gx, w_.gy}, budget, w_.tb, bound, hw::act_cyc_arg(epi_.act, ahalf), 1, kw);
        };
        // R2D (DESIGN 2.49; default on since R2D3, 2.60; 2D_NATW=0: off): an in-place interleaved weight (out_perm)
        // with an L1-sharded output is also planned read in natural column order (the il read: one request per tile
        // over the 8 banks, no permutation, so a writer's columns are consecutive output columns on one or two shard
        // cores); the cheaper plan wins, a tie keeps the strips
        // NAT20 (DESIGN 2.82 "Price"): a row-major output too: under the column map every tile of a core's block is
        // its own row write (32 x W 64 B requests per tile row, issue-bound); read in natural order a core's block is
        // one run of consecutive output columns (one request per datum row)
        if ((out_sg || epi_.rm) && w_.out_perm && !w_.il && !w_.trb && natw_enabled()) {
            cost2d::CandKw kn = kw;
            kn.il = true;
            kn.out_perm = 0;
            // PLAN2 (DESIGN.md 2.118): the two searches take the same bound and nothing from each other: both on the
            // planner's threads, then the same choice
            plan_pool::par_for(2, [&](size_t i) {
                if (i == 0) {
                    strips();
                } else {
                    rn = cost2d::plan(w_.Kt * 32, w_.Nt * 32, Mt * 32, dt, fid,
                                      cost2d::Io{!in_l1, !out_l1, in_mh, in_kw, out_sg, true, in_sg}, {w_.gx, w_.gy}, budget,
                                      w_.tb, bound, hw::act_cyc_arg(epi_.act), 1, kn);
                }
            });
            if (rn && (natw_forced() || !r || rn->first < r->first * (1.0 - TIE))) {
                for (auto& ch : rn->second) {
                    ch.cfg.natw = true;
                }
                r = std::move(rn);
            }
        } else {
            strips();
        }
        std::optional<PlanC> p;
        if (r) {
            PlanC q;
            q.mode = "2D";
            q.t_us = r->first;
            q.tile_h = 32;
            q.Mt = Mt;
            q.blocks = r->second.size();
            q.P = 0;
            q.chunks = r->second;
            for (size_t i = 0; i < q.chunks.size(); ++i) {  // USE2: each chunk's terms
                add_terms(q.terms, q.chunks[i].terms, q.chunks.size() == 1 ? "" : "chunk" + std::to_string(i) + ".");
            }
            p = q;
        }
        return p;
    }
}

bool Planner::tiny1d_ok(uint32_t th) const {
    // 8-row tiles only: the 1D's price on th-row tiles is shown right on device at 8 rows (Galaxy 295372 / 295720, M 40-56,
    // d <= 8), not yet at 16 (§4 TINY10-2); debug hook TINY_1D=16 offers 16-row tiles too (A / B only)
    const std::string h = debug::get_or("TINY_1D", "");
    if (!(th == 8 || (th == 16 && h == "16")) || !hw::tiny_pair_on() || h == "0") {
        return false;  // (TINY_PAIR=0: the head before 2.97, which had no tiny 1D)
    }
    const bool idt = epi_.idt == Dt::BF16 || epi_.idt == Dt::FP32;
    const bool pages = hw::dt_tile_bytes(epi_.idt, th) % 64 == 0 && hw::out_tile_bytes(th, epi_.odt) % 64 == 0;
    const bool wdt = th == 16 || w_.wdtype == WeightDtype::BF16 || w_.wdtype == WeightDtype::FP32;
    return idt && pages && wdt && !epi_.bias && !hw::is_pair(epi_.act) && !epi_.tra && !epi_.rm && !epi_.tern &&
           !epi_.kspl && w_.batch == 1 && w_.tw == 32 && !w_.tr_tiles();
}

bool Planner::pk_ok(uint32_t th) const {
    const std::string h = debug::get_or("TINY_PK", "");
    if (!(th == 8 || th == 16) || !hw::tiny_pair_on() || h == "0") {
        return false;  // (TINY_PAIR=0: the head before 2.97)
    }
    const bool idt = epi_.idt == Dt::BF16 || epi_.idt == Dt::FP32;
    const bool odt = epi_.odt == Dt::BF16 || epi_.odt == Dt::FP32;
    const bool pages = hw::dt_tile_bytes(epi_.idt, th) % 64 == 0 && hw::out_tile_bytes(th, epi_.odt) % 64 == 0;
    return idt && odt && pages && !epi_.bias && !hw::is_pair(epi_.act) && !epi_.tra && !epi_.rm && !epi_.tern &&
           !epi_.kspl && !epi_.coff && w_.batch == 1 && w_.tw == 32 && !w_.tr_tiles();
}

std::optional<PlanC> Planner::plan1d(uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound, uint32_t th) {
    const uint32_t Mt = (M + th - 1) / th;
    // PK (DESIGN.md 2.103): which programs on th-row tiles: 1 the th-row tiles (TINY10), 2 on 32-row tiles (a DRAM
    // output); TINY_PK=force: 2 alone where it applies
    const bool pk = th != 32 && pk_ok(th) && !out_l1;
    const unsigned tiny = th == 32 ? 1u
                                   : ((tiny1d_ok(th) && !(pk && debug::get_or("TINY_PK", "") == "force") ? 1u : 0u) |
                                      (pk ? 2u : 0u));
    // (TINY10: one th-row tile too, as NAT7's: mt_min's one-row-tile allowance)
    if (!(cost1d::mt_min(w_, epi_.tra || epi_.rm || th != 32) <= Mt && Mt <= cost1d::MT_MAX) || w_.Kt < 1 ||
        w_.batch > 1 || tiny == 0) {
        return std::nullopt;
    }
    const auto key = std::make_tuple(M, in_l1, out_l1, th);
    auto it = plans1d_.find(key);
    if (it == plans1d_.end()) {
        const auto r = cost1d::plan(w_, epi_, cb_room_, M, in_l1, out_l1, bound, false, th, false, tiny);
        if (!r && bound) {
            return std::nullopt;  // nothing under the bound (not cached)
        }
        std::optional<PlanC> p;
        if (r) {
            PlanC q;
            q.mode = "1D";
            q.t_us = r->t;
            q.tile_h = th;  // TINY10
            q.Mt = Mt;
            q.blocks = 1;
            q.P = 0;
            q.cfg1d = r->cfg;
            q.cfg1d->fence_early = r->terms.fence_early;  // KRN7: the fence pick (DESIGN.md 2.41)
            add_terms(q.terms, r->terms);  // USE2
            p = q;
        }
        it = plans1d_.emplace(key, p).first;
    }
    const auto& p = it->second;
    if (!p || !bound || p->t_us < *bound) {
        return p;
    }
    return std::nullopt;
}

std::optional<PlanC> Planner::rows(uint32_t M, bool in_l1, bool out_l1) {
    Epilogue e;
    e.act = epi_.act;
    e.odt = epi_.odt;
    e.idt = epi_.idt;
    e.bias = epi_.bias;
    e.bdt = epi_.bdt;
    e.rm = epi_.rm;  // NAT17: the row-major CB in the shapes' L1
    const auto sh = rows::shape(w_, e, M, cb_room_);
    if (!sh) {
        return std::nullopt;
    }
    const auto r = rows_estimate(w_, epi_, M, in_l1, out_l1, cb_room_, 2);
    if (!r) {
        return std::nullopt;
    }
    PlanC p;
    p.mode = "ROWS";
    p.t_us = r->first;
    p.tile_h = 32;
    p.Mt = sh->Mt;
    p.blocks = sh->NB;
    p.P = 0;
    const auto& d = r->second;  // USE2: rows_estimate's detail (us unless noted)
    p.terms = {{"clk", d.clk},         {"busy_cyc", d.busy_cyc}, {"dram_bytes", d.dram_bytes}, {"noc_bytes", d.noc_bytes},
               {"act_max", d.act_max}, {"act_med", d.act_med},   {"t_w", d.t_w},               {"t_ch", d.t_ch},
               {"comp_max", d.comp_max}, {"t_out", d.t_out}};
    return p;
}

std::vector<PlanC> Planner::plan_others(uint32_t M, std::optional<uint32_t> th, bool in_l1, bool out_l1, double bound) {
    std::vector<PlanC> out;
    // (NAT-4: the 2D / 1D / ROWS programs read 32-row tiles only; 16-row tiles above M = 32 are BANDS's)
    auto p2 = (th && *th != 32) ? std::nullopt
                                : plan2d(M, in_l1, out_l1, bound < INF ? std::optional<double>(bound) : std::nullopt);
    if (p2) {
        out.push_back(*p2);
    }
    // (TINY10, DESIGN.md 2.97: the 1D on th-row tiles too, tiny1d_ok)
    if ((one_d || cost1d::enabled()) && (!th || *th == 32 || tiny1d_any(*th))) {
        double b1 = bound;
        for (const auto& p : out) {
            b1 = std::min(b1, p.t_us);
        }
        const std::optional<double> bb = b1 < INF ? std::optional<double>(b1) : std::nullopt;
        auto p1 = one_d ? one_d(M, in_l1, out_l1, bb) : plan1d(M, in_l1, out_l1, bb, th.value_or(32));
        if (p1) {
            out.push_back(*p1);
        }
    }
    // (NAT-4: not with transpose_a / a sub-device; NAT5: in0_column_offset only on a natural-K-order weight)
    // (NAT17: a row-major output too: astream_out's row pages, NAT13-2)
    if ((!th || *th == 32) && !(w_.il || epi_.tra || (epi_.coff && w_.kt8) || w_.subdev)) {
        auto pr = rows(M, in_l1, out_l1);
        if (pr) {
            out.push_back(*pr);
        }
    }
    // bias_add_us: the separate add priced as a conversion of the output's bytes; assumed [A] (DESIGN §2.24 NAT).
    if (epi_.bias) {  // NAT: every family fuses a row bias (NAT5: ROWS too) except with SwiGLU, where it is added after
        const uint32_t out_N = hw::is_pair(epi_.act) ? w_.n_half : w_.N;
        const bool fuses = !hw::is_pair(epi_.act);
        for (auto& p : out) {
            if (!((p.mode == "2D" || p.mode == "1D" || p.mode == "ROWS") && fuses)) {
                p.t_us += bias_add_us(M, out_N, epi_.odt);
            }
        }
    }
    return out;
}

std::pair<PlanC, std::vector<PlanC>> Planner::plan(
    uint32_t M, std::optional<uint32_t> th, const Force& force, bool in_l1, bool out_l1) {
    const std::string* fs = std::get_if<std::string>(&force);
    const uint32_t* fP = std::get_if<uint32_t>(&force);
    const bool fnone = std::holds_alternative<std::monostate>(force);
    // R2D3 (DESIGN.md 2.62): an L1-sharded input (in_sg, set by l1s_choice) is read by the GATHER program: its BANDS
    // plans are priced with that program's senders
    bp_.set_gather_in(in_sg != 0 && in_l1, uint32_t((in_sg >> 16) & 0xffff));  // (R2D5: the shard width)
    // NAT: a weight read tile by tile (w.il: interleaved with ceil(N / 32) % 8 != 0, or [N, K]) has no strips: 1D / 2D.
    // NAT-4: so do transpose_a (the tt in0 sender's swapped strides) and a sub-device (no bank-anchored placement)
    // (NAT5: in0_column_offset: BANDS / ROWS read the window through astream_out's Kt_in / AMM_IN_KOFF on a natural-K-order
    // weight; a bank-major one (kt8) keeps 1D / 2D)
    // (NAT17, NAT13-2: a row-major output is planned on every interleaved family: BANDS / ROWS write row pages too)
    const bool tiles_only = w_.il || epi_.tra || (epi_.coff && w_.kt8) || w_.subdev;
    if (w_.tw != 32 && (fP || (fs && *fs != "1D" && *fs != "2D"))) {  // NAT8 (DESIGN §2.73)
        throw std::invalid_argument("a weight in 32x16 tiles is planned 1D / 2D only");
    }
    if (tiles_only && (fP || (fs && *fs != "1D" && *fs != "2D"))) {
        throw std::invalid_argument(w_.il ? "this weight is read tile by tile in place (1D / 2D plans only)"
                                          : "transpose_a / in0_column_offset / a sub-device: 1D / 2D plans only");
    }
    if (epi_.rm && th && *th != 32) {  // NAT17: the row-major pass and row writers take 32-row tiles (matmul_io)
        throw std::invalid_argument("a row-major output needs 32-row activation tiles");
    }
    // (TINY10: a weight read tile by tile is read by the 1D on th-row tiles where tiny1d_ok)
    if (tiles_only && th && *th != 32 && !tiny1d_any(*th)) {
        throw std::invalid_argument("a weight read tile by tile needs 32-row activation tiles");
    }
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul is applied by the 2D program's kernels only, and the native bar
    // allows no ttnn.addcmul after another family's call: with one, the 2D plan is the only candidate (priced as
    // usual); no 2D plan (or another family forced) refuses the call
    if (epi_.tern) {
        if (!(fnone || (fs && *fs == "2D"))) {
            throw std::invalid_argument("the fused addcmul runs in the 2D plans only (another plan family was forced)");
        }
        auto p = (th && *th != 32) ? std::nullopt : plan2d(M, in_l1, out_l1, std::nullopt);
        if (!p) {
            throw std::invalid_argument("no 2D plan fits this call with the fused addcmul (its operands' CBs)");
        }
        return {*p, {*p}};
    }
    // GCL4 (two-tensor input): the activation is two tensors concatenated over K, read by the 2D program's own in0
    // sender (AMM_IN0_KSPL): the 2D plan is the only candidate (priced as usual)
    if (epi_.kspl) {
        if (!(fnone || (fs && *fs == "2D"))) {
            throw std::invalid_argument("a two-tensor input runs in the 2D plans only (another plan family was forced)");
        }
        auto p = (th && *th != 32) ? std::nullopt : plan2d(M, in_l1, out_l1, std::nullopt);
        if (!p) {
            throw std::invalid_argument("no 2D plan fits this call with a two-tensor input");
        }
        return {*p, {*p}};
    }
    if (fs && *fs == "1D") {
        auto p = plan1d(M, in_l1, out_l1, std::nullopt, th.value_or(32));
        if (!p || (th && *th != 32 && !tiny1d_any(*th))) {  // (TINY10: th-row tiles where tiny1d_ok; PK: pk_ok)
            throw std::invalid_argument("no 1D config");
        }
        return {*p, {*p}};
    }
    if (th && *th != 8 && *th != 16 && *th != 32) {
        throw std::invalid_argument("unsupported activation tile height");
    }
    // (NAT-4: 16-row tiles in one band up to BANDS_MAX_M: tt-metal's 1D / 2D / reuse take them at any M. TINY
    // (DESIGN.md 2.71): 8-row tiles in one band of up to 16 tile rows too (M <= 128), now that their spill and K split
    // run on the 8-row tiles themselves; before, only M <= 32 without a spill)
    if (th && ((*th == 8 && M > TINY8_MAX_M) || (*th == 16 && M > BANDS_MAX_M))) {
        throw std::invalid_argument("tiny tiles above M = 128 (8-row) / 256 (16-row)");
    }
    if (fs && *fs == "ROWS") {
        auto p = rows(M, in_l1, out_l1);
        if (!p || (th && *th != 32)) {
            throw std::invalid_argument("no ROWS config");
        }
        return {*p, {*p}};
    }
    if (fs && *fs == "2D") {
        auto p = plan2d(M, in_l1, out_l1, std::nullopt);
        if (!p || (th && *th != 32)) {
            throw std::invalid_argument("no 2D config");
        }
        return {*p, {*p}};
    }
    static const std::regex exact(R"(P(\d+)c(\d+)k(\d+))");
    std::smatch m;
    if (fs && std::regex_match(*fs, m, exact)) {
        auto p = bp_.estimate5(M, std::stoul(m[1]), th, std::stoul(m[2]), std::stoul(m[3]), in_l1, out_l1);
        if (!p || (th && p->th != *th)) {  // (TINY: the input's tile height, as the unforced walk below)
            throw std::invalid_argument("no such BANDS plan");
        }
        PlanC c = from_bands(*p);
        cross_price(c, bp_, M, th, in_l1, out_l1);  // TINY12
        return {c, {c}};
    }
    const uint32_t Mt32 = (M + 31) / 32;
    const bool others0 = fnone && M > 32;
    std::vector<PlanC> cands;
    // the BANDS jobs (as BandsPlanner::plan_bands), with 2D / ROWS priced after the most promising one
    struct Job {
        double lb;
        uint32_t P, cs, ks;
        BandsVariant v;
        Plan pl;
        bands::Shape5 sh;
    };
    std::vector<Job> jobs;
    Epilogue e;
    e.act = epi_.act;
    e.odt = epi_.odt;
    e.idt = epi_.idt;
    e.bias = epi_.bias;
    e.bdt = epi_.bdt;
    e.rm = epi_.rm;  // NAT17: the row-major CB in the shapes' L1
    // TINY12 (DESIGN.md 2.97): the BANDS jobs are bounded, priced and ordered in the BANDS scope (the BANDS-vs-BANDS order
    // as before 2.97); the 2D / 1D / ROWS candidates are priced after the walk, outside it, against the chosen BANDS
    // plan's cross-mode price (cross_price). BANDS_XP=0: no scope, plan_others inside the walk as before
    const bool scoped = hw::bands_scoped();
    std::optional<hw::BandsHeadScope> walk_scope;
    if (scoped) {
        walk_scope.emplace(true);
    }
    if ((!fnone || M <= BANDS_MAX_M) && !tiles_only) {
        const auto G = w_.live();
        for (uint32_t P = 1; P <= w_.gy; ++P) {
            if (fP && P != *fP) {
                continue;
            }
            if (fs && *fs != "BANDS") {
                continue;
            }
            if (P > 1 && (P - 1) * ((Mt32 + P - 1) / P) >= Mt32) {
                continue;
            }
            for (uint32_t cs : {1u, 2u, 3u}) {
                if (cs > 1) {
                    const auto ss = bands::strip_set(w_, cs);
                    if ((ss ? ss->size() : 0) <= G.size()) {
                        continue;
                    }
                }
                for (uint32_t ks : (P == 1 ? ks_choices(w_.Kt, w_.gy) : std::vector<uint32_t>{1})) {
                    if (w_.Kt % ks) {
                        continue;
                    }
                    const auto sh = bands::shape5(w_, e, M, P, th, cs, ks, std::nullopt, cb_room_);
                    if (!sh || (th && sh->th != *th) || (epi_.rm && sh->th != 32)) {  // (NAT17: rm 32-row tiles)
                        continue;
                    }
                    for (const auto& v : bp_.variants(P, cs, ks, M, th)) {
                        BuildArgs a;
                        a.M = M;
                        a.P = P;
                        a.th = th;
                        a.cs = cs;
                        a.ks = ks;
                        a.in_l1 = in_l1;
                        a.out_l1 = out_l1;
                        a.swap = v.swap;
                        a.act = v.act;
                        a.compact = v.compact;
                        a.l1b_kb = v.l1b;
                        a.cb_room = cb_room_;
                        a.gather_in = bp_.gather_in() && in_l1;  // R2D3
                        a.s_force = a.gather_in ? v.snd : 0;      // R2D5
                        a.in_kw = a.gather_in ? uint32_t((in_sg >> 16) & 0xffff) : 0;
                        auto pl = build(w_, epi_, a);
                        if (pl && !guard::bands_ok(w_, *pl)) {  // GRD: K6 (DESIGN.md §1.2), as BandsPlanner::build5
                            pl.reset();
                        }
                        if (pl) {
                            const double lb = lower_bound(w_, epi_, *pl);
                            jobs.push_back(Job{lb, P, cs, ks, v, std::move(*pl), *sh});
                        }
                    }
                }
            }
        }
    }
    // Branch and bound: visit the BANDS jobs in order of their lower bound; plan_others (2D / 1D / ROWS) is priced once
    // the first job is priced, with the best time so far as its bound; stop when a bound reaches best x (1 + TIE).
    // Per (P, cs, ks) the variant kept is the cheapest, or within TIE the one vpref prefers (DESIGN §2.0 "Ties":
    // onerect > split > aside, then activation on NoC1, then spread over compact).
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.lb < b.lb; });
    double best = bound0.value_or(INF);  // (NAT13: the row-major call's tiled route, plan_call)
    bool others = others0 || (tiles_only && fnone);  // NAT: 1D / 2D at any M for a weight read tile by tile
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> order;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::tuple<double, Detail, BandsVariant, bands::Shape5>> st;
    // PLAN2 (DESIGN.md 2.118): the estimates computed ahead on the planner's threads (plan_pool::Ahead; BANDS_XP=0's
    // walk prices plan_others inside it: the calling thread only). estimate_plan is a function of (w, epi, the job's
    // plan); the plan's rate memo (PlanRates, built by lower_bound here) is shared under its own lock (cost_bands.cpp
    // RuleMemo), its credit entry is read only
    plan_pool::Ahead<std::pair<double, Detail>> spec(
        jobs.size(), [&](size_t i) { return estimate_plan(w_, epi_, jobs[i].pl); }, [&](size_t i) { return jobs[i].lb; },
        [](const std::pair<double, Detail>& r) { return r.first; }, best, 1 + TIE, scoped ? plan_threads() : 1);
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto& j = jobs[i];
        if (i == 1 && others && !scoped) {
            auto o = plan_others(M, th, in_l1, out_l1, best);
            cands.insert(cands.end(), o.begin(), o.end());
            for (const auto& p : cands) {
                best = std::min(best, p.t_us);
            }
            others = false;
        }
        if (j.lb >= best * (1 + TIE)) {
            break;
        }
        auto [t, det] = spec.take(i);
        // PRV-1 (DESIGN §2.42): the walk's stop is exact only if no bound exceeds its estimate (debug builds)
        TT_ASSERT(j.lb <= t * (1 + 1e-9), "BANDS lower_bound {} above its estimate {}", j.lb, t);
        const auto key = std::make_tuple(j.P, j.cs, j.ks);
        auto it = st.find(key);
        const bool sf = bp_.l1b_tie(M, j.P, th, j.cs, j.ks) ||
                        (it != st.end() && wr_tie(det, j.v, std::get<1>(it->second), std::get<2>(it->second)));
        if (it == st.end() || t < std::get<0>(it->second) / (1 + TIE) ||
            (t <= std::get<0>(it->second) * (1 + TIE) && vpref(j.v, sf) > vpref(std::get<2>(it->second), sf))) {
            if (it == st.end()) {
                order.push_back(key);
            }
            st[key] = std::make_tuple(t, det, j.v, j.sh);
        }
        best = std::min(best, t);
    }
    spec.finish();
    walk_scope.reset();
    const size_t nb0 = cands.size();  // (BANDS_XP=0: plan_others' candidates may come first)
    for (const auto& key : order) {
        const auto& [t, det, v, sh] = st.at(key);
        BandsCand c;
        c.t_us = t;
        c.det = det;  // USE2: the reported terms (from_bands; never read by the walk)
        c.v = v;
        c.th = sh.th;
        c.Mt = sh.Mt;
        std::tie(c.P, c.cs, c.ks) = key;
        cands.push_back(from_bands(c));
    }
    // TINY12: the BANDS plan the walk chose (its first cheapest, as the pick below would take it), re-priced for the
    // cross-mode comparison; the other BANDS candidates keep their walk prices and take no part in it
    std::optional<size_t> bw;
    if (scoped && cands.size() > nb0) {
        bw = nb0;
        for (size_t i = nb0 + 1; i < cands.size(); ++i) {
            if (cands[i].t_us < cands[*bw].t_us) {
                bw = i;
            }
        }
        for (size_t i = nb0; i < cands.size(); ++i) {
            cands[i].t_bands = cands[i].t_us;
        }
        cross_price(cands[*bw], bp_, M, th, in_l1, out_l1);
        best = std::min(bound0.value_or(INF), cands[*bw].t_us);
    }
    if (others) {
        auto o = plan_others(M, th, in_l1, out_l1, best);
        cands.insert(cands.end(), o.begin(), o.end());
    }
    if (cands.empty()) {
        throw std::invalid_argument("no feasible plan");
    }
    auto in_pick = [&](size_t i) { return !bw || i == *bw || cands[i].mode != "BANDS"; };
    size_t pk = 0;
    while (!in_pick(pk)) {
        ++pk;
    }
    for (size_t i = pk + 1; i < cands.size(); ++i) {
        if (in_pick(i) && cands[i].t_us < cands[pk].t_us) {
            pk = i;
        }
    }
    PlanC pick = cands[pk];
    if (fnone && M > 32 && (!th || *th == 32) && pick.mode == "BANDS" && pick.ks == 1 && Mt32 <= w_.gy &&
        w_.Nt <= w_.gx) {  // (NAT-4: not for 16-row tiles, which only BANDS reads)  // kept rule (M bands only, QKV)
        // The kept rule: 2D when its single-chunk plan has pcm = pcn = 1, over a BANDS pick without K split. A
        // measured override, not a price: the BANDS model prices qsa_kv / shared_fused M=64 P2 at 9.2 / 7.8 us,
        // measured 9.3-9.9 / 12.2-13.6, 2D 8.8-9.1 / 8.3-8.9 (DESIGN §2.1 table; RB s11, §2.18 QKV).
        auto p2 = plan2d(M, in_l1, out_l1, std::nullopt);
        if (p2 && p2->chunks.size() == 1 && p2->chunks[0].cfg.pcm == 1 && p2->chunks[0].cfg.pcn == 1) {
            bool in = false;
            for (const auto& c : cands) {
                in = in || same_plan(c, *p2);
            }
            if (!in) {
                cands.push_back(*p2);
            }
            pick = *p2;
        }
    }
    return {pick, cands};
}

}  // namespace ttnn::experimental::prim::automatmul::cost
