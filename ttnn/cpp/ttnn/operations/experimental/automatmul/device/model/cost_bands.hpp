// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// First-principles time model of the weight-streaming mode (port of _cost_bands.py: Geometry, build, channel_rates,
// port_phases, mc_resources / mc_sets, simulate, lower_bound, estimate_plan, xch_cycles, xchg_cycles, chain_price).
// The program is rebuilt as program5 builds it and run as a discrete-event model of every member core's engines; the
// clock is the TDP fixed point (clock.hpp). Constants are _cost_bands.Consts at their defaults: the Python experiment
// switches (AMM_MC_RISS, AMM_MC_XCRED, AMM_MC_XPAGE, REQ_HOL, RECV_LAND, FWD_LINK_SHARE, ...) are not ported; their
// default branch is. Python's dict insertion orders are kept wherever they decide a float sum or a tie.
//
// What a BANDS call costs (DESIGN §2.3 Cost model, §2.18 BSM / BSM2, §2.38-2.39): T = fixed_us(f) + end(f), floored by
// launch_floor. fixed_us is the launch gap and wstream's preamble in AICLK cycles (T_LAUNCH_CYC + T_PRE_W_CYC); end is
// the last member core's end from the first weight request, in us: the later of each member's compute end and its
// output stage (epilogue, write issue, the write phase, the write barrier). A member's compute end is a max over its
// arrivals (weight block, activation chunk) plus the compute behind them: streams and compute overlap (a max of
// chains); the output stage, the write barrier and the fixed terms are added after it. Units: the timeline is in us;
// per-operation costs are AICLK cycles, converted at the clock f being tried (us = cycles / (f x 1e3)); rates are GB/s
// (= B per ns) or B per cycle.
//
// Clock: estimate_plan solves f = clock(activity(T(f))) (clk::solve_clock, regula falsi, tolerance 1e-3): activity =
// (busy cycles x in0_k + k_dram_b x DRAM bytes + k_noc_b x NoC bytes, §2.72) / T, the clock read from the die's TDP
// contour for the weight's dtype and fidelity (DESIGN §1.8, §2.0 Clock, §2.10). Some state carries from one clock
// iteration to the next (each bank's busy fraction ub; with BANDS_SIM=1 also the forward rounds fwd_iv), so the solved
// price depends on the iteration path (DESIGN §2.38: hysteresis of the iterated state, not a device mechanism).
// lower_bound prices at F_MAX and then at the clock's fixed point in closed form (clk::fixed_clock, DESIGN §2.36).

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../automatmul_weight_layout.hpp"
#include "../bands/bands_geometry.hpp"
#include "noc.hpp"
#include "dispatch.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

using XY = noc::XY;

// A Blackhole die as the model needs it (_cost_bands.Geometry): physical NoC position of each logical core.
struct Geometry {
    std::map<Core, std::array<uint32_t, 4>> co;
    std::vector<int> phys_x;
    int east_anchor = 6;
    int gx = 11, gy = 10;
    std::vector<std::pair<Core, XY>> phys_order;  // insertion order of _cost_bands.Geometry.phys
    std::map<Core, XY> phys;
    std::map<XY, Core> inv;  // translated NoC0 (x, y) -> logical core

    // phys_x: the NoC0 column of each logical column (WeightLayout::phys_x: the column model; a die's for the guard);
    // empty: inferred from east_anchor (phys_columns), as offline records without the field are
    Geometry(int east_anchor, int gx, int gy, const std::map<Core, std::array<uint32_t, 4>>& co,
             const std::vector<int>& phys_x = {});
    XY ph(const Core& c) const { return phys.at(c); }
    static int hops0(XY s, XY d);
    static int hops1(XY s, XY d);
    static std::vector<std::pair<XY, XY>> path0(XY s, XY d);
    static std::vector<std::pair<XY, XY>> path1(XY s, XY d);
};
std::vector<int> phys_columns(int east_anchor, int gx, const std::map<Core, std::array<uint32_t, 4>>& co);
int east_anchor_of(const WeightLayout& w);
Geometry geometry(const WeightLayout& w);
const Geometry& geometry_ref(const WeightLayout& w);  // P7: per-thread memo of geometry(w)
// HRV2 (DESIGN.md 2.53): the geometries the K5 / K6 / K7 broadcast guard checks (amm_guard.hpp: the planner's BANDS
// filter and every launch check). A broadcast tree's links and hops are physical, so hang safety is checked per die like
// the DRAM door tables: the column model's geometry (geometry(w), the plan's own) and each probed die layout
// (WeightLayout::die_phys_x; HRV3: every layout a die's hop distances fit) that differs from it. Per-thread memo
std::shared_ptr<const std::vector<Geometry>> guard_geometries(const WeightLayout& w);
// ISR: the static request VC of each bank's weight readers for one program (_cost_bands.door_vcs): noc::assign_vcs
// over the program's (logical reader core, bank) request routes on noc_w. -> bank -> vc
std::map<uint32_t, uint32_t> door_vcs(const WeightLayout& w, const std::vector<std::pair<Core, uint32_t>>& readers,
                                      int noc_w);

// The call's epilogue as the cost model reads it from the weight (w.act, w.odt, w.half32).
// ISR-5: an L1-sharded output's shard geometry: shard s = (r / mh) * ncol + q holds output tile rows [r mh, (r+1) mh)
// and tile columns [q kw, (q+1) kw) on cores[s] (_l1s.shard_geom; the Python's w.out_geo)
struct OutGeo {
    uint32_t mh = 1, kw = 1, ncol = 1;
    std::vector<Core> cores;
    bool operator==(const OutGeo&) const = default;
};

struct CostEpi {
    std::optional<ActKey> act;  // act_variant applied
    Dt odt = Dt::BF16;  // output dtype (bytes: hw::out_scale / out_tile_bytes)
    Dt idt = Dt::BF16;  // activation dtype (bytes: hw::in_scale / dt_tile_bytes)
    bool half32 = false;
    bool bias = false;  // NAT: a fused bias (BANDS / GATHER native; other modes add it after: bias_add_us)
    Dt bdt = Dt::BF16;  // NAT: the bias's dtype (its CB bytes)
    bool tra = false;   // NAT-4: transpose_a (the activation stored [K, M]; 1D / 2D with the tt in0 sender, C++ only)
    bool coff = false;  // NAT5: in0_column_offset (a K-column window of a wider activation; 1D / 2D, tt in0 sender)
    bool rm = false;    // NAT12b: a row-major output (1D / 2D, one output block per core, no remainder subblock)
    // GCL5 (C9, DESIGN.md 2.76): tt-metal's fused addcmul out = a + s (y + bias) b (0 none; 1 b [M, N]; 2 b one row):
    // only the 2D plan applies it (in its kernels): with one, the planners offer 2D plans only; the operands' dtypes
    uint32_t tern = 0;
    Dt tadt = Dt::BF16, tbdt = Dt::BF16;
    bool tern_s1 = true;
    bool fp32_out() const { return odt == Dt::FP32; }
    std::optional<OutGeo> out_geo;  // ISR-5: set for an L1-sharded output (native_matmul plan_entry)
    uint32_t ochunk = 0;  // GCL4 (C8): the output written as column chunks of ochunk tiles (2D only; 0: one output)
    // GCL4 (two-tensor input, Epilogue::kspl): the activation is two tensors concatenated over K, the first kspl K
    // tiles wide: 2D with automatmul's in0 sender only, every K block inside one tensor (0: one tensor)
    uint32_t kspl = 0;
};

struct Reader {
    Core core;
    uint32_t bank = 0, w = 0, blk = 0, nb = 0, Gw = 0, D = 0;
    std::vector<Core> partners;
    double piece = 0;
    uint32_t band = 0;
    double iss = 0;  // ISR: RISC cycles per request of the wstream loop this reader runs (C_ISS_ROW / C_ISS_PIECE)
};

struct AGroup {
    uint32_t band = 0;
    std::vector<Core> members;
    std::vector<bands::Rect> rects;
    std::vector<Core> senders;
    uint32_t S = 1;
    int m_valid = 0;
};

// (group, rect) -> multicast resource (mc_resources), with the 'split' route crossings (soft) and the crossing-credit
// groups (xc)
struct McRes {
    std::map<std::pair<int, int>, int> res;
    std::set<std::pair<int, int>> soft, xc;
    std::map<int, std::set<int>> soft_x;  // FIT2b: group -> the groups whose routes cross its soft rectangles
};

struct PlanRates;  // P8: channel_rates' clock-free parts, cached on the plan (cost_bands.cpp)
struct FwdPre;     // PLAN2: the forward rounds' routes and their crossings, clock-free, cached on the plan (cost_bands_sim.cpp)
// One built BANDS variant (_cost_bands.build's dict) plus the state the clock iterations carry (pl["_ub"], _mc_res).
struct Plan {
    bands::Shape5 sh;
    bands::Layout lay;
    bool swap = false;
    int noc_a = 1, noc_w = 0;
    std::map<uint32_t, uint32_t> Dw;
    uint32_t wslot = 0, KCB = 1;
    std::vector<Reader> readers;
    std::vector<Core> member_order;                            // member_of's insertion order
    std::map<Core, std::pair<size_t, uint32_t>> member_of;     // core -> (layout group index, band)
    std::vector<Core> member_w_order;                          // member_w's insertion order
    std::map<Core, uint32_t> member_w;
    std::vector<AGroup> agroups;
    uint32_t Ga = 1, nchunk = 1, ks = 1, P = 1, cs = 1, th = 32, m_r = 1, kb = 1, NB = 1, Da = 1, act_tb = 0, M = 0;
    bool in_l1 = false, out_l1 = false, spill = false, compact = false;
    bool gather_in = false;  // R2D3: BuildArgs::gather_in (the GATHER program over an L1-sharded input)
    bool s_forced = false;   // R2D5: the GATHER program with its senders forced (BuildArgs::s_force)
    uint32_t g_ikw = 0;      // R2D5: GATHER's input shard width in tiles (one read per run of a shard row); 0: per tile
    std::string act = "onerect";
    std::vector<Core> bbox;
    // carried between clock iterations
    std::optional<std::map<uint32_t, double>> ub;
    std::optional<McRes> mc_res;
    // BSM (FWD_OVERLAP): the previous iteration's forward rounds, core -> [(round, (start, end))] in insertion order
    std::optional<std::map<Core, std::vector<std::pair<uint32_t, std::pair<double, double>>>>> fwd_iv;
    // BSM2: the DRAM output writes' busiest resource, bytes (write_load_max; cached)
    std::optional<double> wr_mx;
    // ISR-5: an L1-sharded output's geometry (build: epi.out_geo when out_l1) and its writes' NoC0 links (out_l1_links)
    std::optional<OutGeo> out_geo;
    std::optional<std::map<Core, std::map<noc::Link, double>>> ol_links;
    // FIT2b: an L1 input's page landing per sender (l1_page_cyc) and an L1-interleaved output's busiest write link, bytes
    // (both clock-independent; cached)
    std::optional<std::map<Core, double>> l1pg;
    std::optional<double> owl1_mx;
    mutable std::shared_ptr<PlanRates> rates;
    mutable std::shared_ptr<const FwdPre> fwd_pre;  // PLAN2
};

// the traced period of the same launch with nothing to run (us), the replay share excluded (BSM launch_floor)
// E(n) + ncb CB(n) - REPLAY_US / 10, through the measured points DISP_N / DISP_E / DISP_CB (cost_bands_internal.hpp)
// PIN-1 (DESIGN.md 2.48): at the clock f (the dispatcher's RISC work, AICLK; measured at 1.35 GHz)
double launch_floor(const Plan& pl, double f, std::optional<uint32_t> ncb = std::nullopt);
// TINY6 (DESIGN.md 2.78 (c), §2.97): the per-core part of that period (the plan's cores less one core, same CBs), at f:
// the launch's per-core work, added to the call's span (cost_bands_sim.cpp)
double launch_cores_us(const Plan& pl, double f, std::optional<uint32_t> ncb = std::nullopt);
// per-call time outside the simulated timeline at AICLK f (us): the launch gap and the kernel's preamble (fixed_us)
double fixed_us(double f, std::optional<double> pre = std::nullopt);
// TRC: a BANDS launch's dispatch terms (every config destination is a kernel-group rectangle of the bbox); not in t_us
dispatch::Terms dispatch_terms_bands(const Plan& pl, double f, int64_t calls = 10);

struct BuildArgs {
    uint32_t M = 0, P = 1;
    std::optional<uint32_t> th;
    uint32_t cs = 1, ks = 1;
    bool in_l1 = false, out_l1 = false, swap = false;
    std::string act = "onerect";
    bool compact = false;
    std::optional<uint32_t> l1b_kb, cb_room;
    // R2D3 (DESIGN.md 2.62): an L1-sharded input, i.e. the GATHER program (bands_program's gather variant,
    // l1s_astream.cpp): its own sender rule (no four-sender L1 split outside bank-major strips)
    bool gather_in = false;
    // R2D5 (DESIGN.md 2.66): GATHER's senders per band forced (s_force, plan="gather:S=n"); 0: the program's rule
    uint32_t s_force = 0;
    // R2D5 (DESIGN.md 2.66): the L1-sharded input's shard width in tiles (Planner::in_sg; GATHER's read runs)
    uint32_t in_kw = 0;
};

std::optional<Plan> build(const WeightLayout& w, const CostEpi& epi, const BuildArgs& a);
// R2D5 (DESIGN.md 2.66): debug hook BANDS_GPROG ("1": GATHER priced as program_gather runs it; default off)
bool gather_prog_enabled();
int bands_swap_force();  // TINY4: debug hook BANDS_SWAP (-1: both variants)

struct Detail {
    double t_bank = 0, t_link = 0, act_end = 0, w_end = 0, comp_end = 0, t_w = 0, end = 0, wr_delay = 0, busy_cyc = 0;
    uint32_t cores = 0;
    double dram_bytes = 0, noc_bytes = 0, clk = 0;
    // TRC's replay boundary share at the solved clock (dispatch_terms_bands: reset wait + the dispatch with binaries over
    // the protocol's calls a trace), us: reported only (the scorer's term, FIT-3b), not in the price
    double replay10 = 0;
    // TINY11 (§2.97): the th < 32 compute's cycles (busy core-cycles before its power per busy cycle) and their TDP
    // activity (the part of busy_cyc they make, before in0_k), and its MVMUL cycles (FPU duty = tiny_mv / tiny_cyc); reported only
    double tiny_cyc = 0, tiny_kcyc = 0, tiny_mv = 0;
    // estimate_plan's det.update: the plan's shape (wr_tie reads them)
    uint32_t Da = 0, NB = 0, nchunk = 0, Ga = 0;
    std::vector<uint32_t> S;
};

// GB/s per DRAM channel and bank bytes incl. activation pages (channel_rates)
std::pair<std::array<double, 8>, std::array<double, 8>> channel_rates(
    const WeightLayout& w, const Geometry& die, const Plan& pl, double f);
// one pass of the engine model at AICLK f -> (end us, busy cycles, detail); updates pl.ub / pl.mc_res as Python does
// P7 (DESIGN §2.38): by default the per-block recurrences run as closed forms (Sim::closed); debug hook BANDS_SIM=1
// runs the per-block simulation (an offline reference). Both share the setup and the tails.
std::tuple<double, double, Detail> simulate(const WeightLayout& w, const CostEpi& epi, Plan& pl, double f);
// A bound for the branch and bound (plan_bands): the launch terms plus the larger of the first response + the busiest
// bank's bytes and the busiest core's compute / multicast / page issue, at the TDP clock's fixed point.
double lower_bound(const WeightLayout& w, const CostEpi& epi, const Plan& pl);

// GLX (_cost_bands.C.WLAT_START): the BANDS first fill's door wait at busy fraction 1 (every reader of a bank issues its
// first DEPTH blocks at launch, so the door is saturated then). Off by default (QB2 prices unchanged); the die contour
// turns it on for Blackhole Galaxy chips (AMM_GLX_WLAT=0: off), as _clockcal.install does. Process-wide.
bool wlat_start();
void set_wlat_start(bool on);
// TINY18 (DESIGN.md 2.97 TINY18, section 4 TINY18-1): the process plans for a Blackhole Galaxy (the die contour sets it
// for every Galaxy die, whatever AMM_GLX_WLAT; set_wlat_start(true), which only a Galaxy setup calls, sets it too, so the
// offline harnesses' Galaxy cases see it). Process-wide, set once at device open (one cluster type per process)
bool galaxy();
void set_galaxy(bool on);
// (t_us, detail): AICLK at the TDP fixed point
std::pair<double, Detail> estimate_plan(const WeightLayout& w, const CostEpi& epi, Plan& pl);

// ROWS priced (_cost_bands.rows_estimate): (t_us, detail) or nullopt (ROWS does not apply)
struct RowsDetail {
    double busy_cyc = 0, dram_bytes = 0, noc_bytes = 0, act_max = 0, act_med = 0, t_w = 0, t_ch = 0, comp_max = 0;
    double t_out = 0, clk = 0;
};
std::optional<std::pair<double, RowsDetail>> rows_estimate(
    const WeightLayout& w, const CostEpi& epi, uint32_t M, bool in_l1, bool out_l1, std::optional<uint32_t> cb_room,
    uint32_t n1_rows = 2);

// FIT2b (DESIGN.md 2.48): the K-split partial exchange, idle (MEAS_dm s9C's 205 + 33 per 2 KB) or with its data at
// share_bclk (the exchange flow's link share under the weight readers' responses), then the semaphore increment at
// band 0's core `hops` away
double xch_cycles(double nbytes, double hops, double share_bclk = 1e9);
double xchg_cycles(
    double nw = 32, double hops = 10, double tile_bytes = 2048, double chunk_bytes = 16384, double H_mc = 10,
    double dests = 100, bool spread = true, double ahead_chunks = 1);

std::string dtype_name(const WeightLayout& w);
std::string fid_name(Fidelity f);

}  // namespace ttnn::experimental::prim::automatmul::cost
