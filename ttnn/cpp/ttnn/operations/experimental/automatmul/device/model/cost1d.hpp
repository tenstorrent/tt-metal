// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// First-principles time model of the 1D activation-multicast program (port of _mode1d.py's price: ch_blind, layout,
// in0 page costs, req_occ / ch_time_us, door_kresp (cost1d_kresp.cpp), door_fluid, bbox, span_hops, in1_shape,
// _slots, candidates (incl. K17), in1_block_us, write_link_pages, out_door_pages, out_writer, simulate, estimate,
// lower_bound, _pref, choose, parse_tt / tt_cfg, plan, readahead_steal, strip_hol_cyc, strip_vcs / strip_vcmap,
// weight_segments, core_layout). program_1d is ported in device/mode1d/mode1d_program.cpp.
// Constants are _cost2d.C / _mode1d's at their defaults. Environment switches: AMM_1D (the mode in the planner, read
// per Planner as _mode1d.enabled()) is honoured; AMM_1D_NOC (1), AMM_1D_IN0 / _CORNER / _IBW / _PLACE / _NS1 / _SUB
// (unset: every candidate) and the debug hooks 1D_WVC (bank & 3), 1D_WFLUSH (1), 1D_WNOC (NoC1 for a DRAM output) are
// ported at their defaults only (the candidate filters are CandKw fields for direct callers).
// How the price is built (simulate / estimate), its units and the clock solve: see the header of cost1d.cpp. The 1D
// mode's design: DESIGN §2.5; its data-movement rounds: §2.18 (N2-N16, CLK, TRC); the il read: §2.29, §2.30, §2.33
// (IBW, rounds 1-19 incl. DBK rounds 17-19); the compute pipeline: §2.32 (CMO); planning speed: §2.38 / §2.39 (P7 /
// P8). Constant sources below: FITTED marks a value fitted to measurements; PROVENANCE UNKNOWN one with no source
// found.

#pragma once

#include "dispatch.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../automatmul_weight_layout.hpp"
#include "noc.hpp"

namespace ttnn::experimental::prim::automatmul::cost {
struct CostEpi;
}

namespace ttnn::experimental::prim::automatmul::cost1d {

using XY = noc::XY;
using Seg = std::array<int64_t, 3>;  // (c0, width, bank) of one live strip, column order
using Segs = std::vector<Seg>;

// the mode's M range: 2..16 row tiles (one M block per core, in0 CB = Mt x ibw): a candidate-space choice (DESIGN §2.5)
inline constexpr int64_t MT_MIN = 2, MT_MAX = 16;
// NAT: a weight read tile by tile (WeightLayout::il) has no BANDS plan: 1D also at one row tile (M <= 32). Not for
// other weights: at one row tile 1D measured 0-1.8 us slower than BANDS in 3 of 4 decode shapes where the two prices sit
// within the BANDS model's own +-1 us error (DESIGN 2.24 NAT-8), so a 1D pick there would be a coin toss
inline int64_t mt_min(const WeightLayout& w) { return w.il ? 1 : MT_MIN; }
// NAT-4: also at one row tile where no BANDS plan exists for the call: transpose_a (1D / 2D only), a sub-device
inline int64_t mt_min(const WeightLayout& w, bool no_bands) { return (w.il || no_bands || w.subdev) ? 1 : MT_MIN; }
// the CBs' L1 budget per core (as the 2D default; the caller's cb_room lowers it): a software choice (DESIGN §2.5)
inline constexpr uint32_t L1_CB_BUDGET = 1400 * 1024;
// CH_SHARED_BCLK: B per AICLK cycle of a channel whose responses share a physical link with another's. FITTED: the
// median (28-42) of 26 placement-blind / near configurations (w2_rd1d, NOC-27 ~32; register class COMP). Since N14 only
// strip_hol_cyc's piece time reads it (DESIGN §2.18 N14 "Landed together"). FIT2 piece 6 (§2.48): its shared-link
// replacement moved the same blind sub-device picks as RD1_GBPS's (measured slower on a 7-west die): kept (F, open).
inline constexpr double CH_SHARED_BCLK = 34.8;
// tt-metal's in0 sender, cycles per L1 page (TensorAccessor divide over 110 L1 banks). Measured: N14 stamps on p04t03
// (lmh_odd M=256 L1 tt: 3.31 k = L_PAGE_L1 + 64 x 44.7), DESIGN §2.18 N14
inline constexpr double C_PG_L1_TT = 44.7;
// the GDDR channel at 1.35 GHz in B per AICLK cycle (63.3 GB/s / 1.35 = 46.9): door_kresp's clock when f is not given
// and the _pref placement tie-break's channel rate. Derived: noc::CH_GBPS at F_MAX (rounded)
inline constexpr double DOOR_REF_BCLK = 47.0;
// K_RESP: responses a DRAM door streams at once (the response class's VC numbers, dateline x buddy, with the dateline
// bit clear at the door's injection: two packets at once).
// Measured: N14 stamps (K=2 fits sq4k / gdn blind doors; K=1 is 5-9 % over on near layouts), DESIGN §2.18 N14.
// Which K_RESP are active (the door's queue head) is a size-biased pair by bytes, priced in expectation in closed form
// (cost1d_kresp.cpp; PLN, DESIGN §2.50: it replaced N14's 32 seeded draws)
inline constexpr int K_RESP = 2;
// ties: prices within 5e-4 are decided by preference (the clock solve's resolution). DESIGN §2.0 "Ties"
inline constexpr double TIE = 5e-4;

enum class Place : uint8_t { Blind = 0, Near = 1, Rows = 2 };
std::string place_name(Place p);

// the die a 1D plan is priced on (_mode1d's geo = (east anchor, gx, gy[, physical columns]))
struct Geo {
    int east = 6;
    int gx = 11, gy = 10;
    std::optional<std::vector<int>> phys_x;
    int oy = 0;  // NAT-4: a sub-device view's first die row (its logical row y is die row y + oy)
    // FIT2 (DESIGN.md 2.48 piece 8): the columns the 1D placement is decided on when they differ from phys_x (the harvest
    // margin prices a placement made on the column model with the routes of a 5- or 7-west die)
    std::optional<std::vector<int>> place_x;
    auto operator<=>(const Geo&) const = default;
    XY phys(const Core& c) const;  // _geometry(geo).phys[c]
};

// _mode1d.candidates' cfg dict
struct Cfg {
    uint32_t pcn = 1, n = 1;
    std::optional<std::pair<uint32_t, uint32_t>> bbox;
    uint32_t ibw = 1, sh = 1, sw = 1;
    bool pad = false;
    bool in0_amm = false;  // in0 "amm" (else "tt")
    bool corner = true;
    uint32_t nslot0 = 2, nslot1 = 2, Mt = 0, Nt = 0;
    Place place = Place::Blind;
    bool w_interleaved = false;
    // NAT: a tile-by-tile weight (WeightLayout::il): bank loads per K block from the page map (kt: the weight's K tiles;
    // trb: stored [N, K], tile (k, n) at page n Kt + k)
    bool il = false, trb = false;
    bool mmb = false;  // NWT R2: transposed-tile storage (WeightLayout::ttr): matmul_block runs, priced as such
    uint32_t th = 32;  // NAT7: the activation / output tile's rows (8 / 16: tt-metal's tiny tiles; matmul_block)
    uint32_t kt = 0;
    // BLK (DESIGN.md 2.46): q of the [N, K] weight's K-strip read (AMM_IN1_TRB8; 0: tile by tile), trb8_q
    uint32_t trb8 = 0;
    std::optional<Geo> geo;  // absent: tt_cfg (tt-metal's own program)
    std::optional<double> oscale;  // epilogue keys, present only when not the default
    std::optional<uint32_t> ocb;
    bool dst16 = false;  // ISR-7: a caller's bf16 Dst (cfg "dst16": the bf16-Dst contour, clk::clock dst16)
    double osc() const { return oscale.value_or(1.0); }
    std::optional<uint32_t> atb;  // activation bytes per tile (NAT: bf8 / bf4 / fp32 in0), present only when not 2048
    uint32_t atbv() const { return atb.value_or(2048); }
    bool bias = false;  // NAT: a fused bias (the bias / scratch CBs, the last block's bias pass)
    bool tra = false;   // NAT-4: transpose_a (the in0 transpose pass per K block; tt sender)
    bool rm = false;    // NAT12b: a row-major output (NAT20: cost2d rm_* terms)
    // NAT20: a row-major output's writer column map: the in-place weight's AMM_OUT_PERM_WB (0: natural columns). Each
    // tile of a core's block is then its own output column run (one request per tile and datum row)
    uint32_t rm_wb = 0;
    uint32_t l1b = 0;   // NAT-4: an L1 weight's banks (0: DRAM)
    uint32_t l1shr = 0, l1shc = 0;  // NAT-4: an L1-sharded weight's shard in tiles (0: interleaved)
    bool subdev = false;  // NAT-4: planned on a sub-device's rectangle (WeightLayout::subdev)
    // KRN7: the plan's fence pick (an output of pricing, Terms::fence_early, set by the planner on the chosen cfg; never
    // an input of the price)
    bool fence_early = false;
    // FAB (DESIGN.md 2.41 item 4, under the fabric bit only): the dedicated in0 sender. The slices keep the blind corner
    // layout (the SE corner core is a receiver like the others); one extra core one row below the box's SE corner
    // reads the activation pages whole on NoC0 (RISCV_0, the MRISC doors: no 1 KiB split) and multicasts them into
    // the box on NoC1 (RISCV_1); no compute, no weight columns, no output (mode1d_program.cpp, kernels in0d_rd.cpp /
    // in0d_mc.cpp)
    bool ded = false;
    // NAT8 (DESIGN §2.73): the weight's (and output's) tile width: 32, or 16 (32x16 weight tiles: 8 MVMULs and half the
    // SrcA datums per pair, [32, 16] output / partials tiles; cost2d's mm_pair_cycles tw)
    uint32_t tw = 32;
    // PK (DESIGN.md 2.103): a th-row call (th = 32 / pk) computed on 32-row tiles (0: off). Mt, th, atb, ocb and the
    // subblocks are the 32-row compute's; pk_mt is the tensor's th-row tile rows, pk_pb / pk_ob an activation / output
    // page's bytes: the amm sender reads pk_mt x ibw pages a block (in0_pages), the multicast carries the block's 32-row
    // tiles (in0_mc_bytes), the writer writes pk_mt x pcn pages (in pieces of half a page at th 8)
    uint32_t pk = 0, pk_mt = 0, pk_pb = 0, pk_ob = 0;
    // TINY16 (DESIGN.md 2.97 TINY16): the finest slice width the grid allows (cdiv(Nt, its cores)): PK's compute test is
    // taken at that split, so a wider slice (fewer cores, longer blocks) does not make a call compute-bound
    uint32_t pk_pcn0 = 0;
    // TINY17 (DESIGN.md 2.97 TINY17): PK in place of the th-row program's pick (cost1d::plan): the th-row 1D took the
    // call on the terms PK shares with it (the sender's th-row pages, the il weight read, the writer's th-row pages), so
    // PK's compute test (pk_pcn0) is not taken; PK is priced against the th-row program's price only
    bool pk_rep = false;
};

struct Terms {
    double f = 0, fill = 0, compute = 0, reload = 0, blk_c = 0, blk_in0_rd = 0, blk_in0_mc = 0, blk_in1_rd = 0;
    double exp_in0 = 0, exp_in1 = 0, out_w = 0, out_tail = 0, cyc = 0, busy = 0;
    std::optional<dispatch::Terms> disp;  // TRC: the dispatch terms (disp in the price as a floor)
    uint32_t cores = 0, nb = 0;
    bool fence_early = false;  // KRN7: the DRAM output's fence priced cheaper early (DESIGN.md 2.41)
};

struct Io {
    bool din = true, dout = true;  // input / output in DRAM (_cost2d._io)
};

// candidate filters and output pricing (_mode1d.candidates' keywords; the planner's: defaults + epi_kw + geo)
struct CandKw {
    std::vector<bool> in0s{false, true};  // ("tt", "amm")
    std::vector<bool> corners{true};
    std::optional<uint32_t> ibw_only, ns1_only;
    std::optional<std::pair<uint32_t, uint32_t>> sub_only;
    std::optional<uint32_t> pcn_only;  // TINY18: one slice width only (PK_CALL: the passing PK pick's slice)
    std::vector<Place> places{Place::Blind, Place::Near, Place::Rows};
    bool w_interleaved = false, pair = false;
    bool il = false, trb = false;  // NAT: WeightLayout::il / trb (the read's bank map)
    bool mmb = false;              // NWT R2: WeightLayout::ttr: matmul_block priced
    uint32_t th = 32;              // NAT7: tiny activation tiles (atb / ocb / oscale th-row; mmb; the tt sender)
    bool trb8 = false;             // BLK: trb8_weight(w)
    double oscale = 1.0;
    uint32_t ocb = 2048;
    uint32_t atb = 2048;  // activation bytes per tile (hw::dt_tile_bytes(idt, 32))
    bool bias = false;    // NAT: a fused bias (C++ only)
    uint32_t bias_tb = 2048;  // NAT: its tile bytes (dtype)
    bool tra = false;         // NAT-4: transpose_a
    bool rm = false;          // NAT12b: a row-major output
    // NAT20: a row-major output's writer column map: the in-place weight's AMM_OUT_PERM_WB (0: natural columns). Each
    // tile of a core's block is then its own output column run (one request per tile and datum row)
    uint32_t rm_wb = 0;
    uint32_t l1b = 0;         // NAT-4: an L1 weight's banks
    uint32_t l1shr = 0, l1shc = 0;
    bool subdev = false;      // NAT-4: WeightLayout::subdev
    Geo geo;
    std::optional<Segs> segs;
    bool dst16 = false;  // ISR-7
    bool ded = false;    // FAB: offer the dedicated in0 sender (Cfg::ded): the fabric bit with a DRAM activation
    uint32_t tw = 32;    // NAT8: WeightLayout::tw (Cfg::tw)
    uint32_t pk = 0, pk_mt = 0, pk_pb = 0, pk_ob = 0;  // PK (DESIGN.md 2.103): Cfg's (candidates on 32-row tiles)
    bool pk_rep = false;  // TINY17: Cfg::pk_rep
};

// ---- geometry
struct Layout {
    std::vector<Core> holder;  // core of each N slice
    Core snd;
    uint32_t bx = 0, by = 0;
    bool ok = false;                   // sender at the bounding box's SE corner
    std::array<int64_t, 8> row_bytes{};  // weight bytes per K row per bank
    std::array<bool, 8> shared{};        // a bank's responses share a physical NoC0 link with another bank's
    int64_t link_max = 0;                // bytes per K row on the busiest physical NoC0 link
    std::array<int64_t, 8> row_reqs{};   // requests per K row per bank
    // PLAN1 (planning time): the program's core rectangles, counted once per memoised layout (dispatch_terms asked for
    // them per candidate and clock): n_rects(holder) and n_rects(holder less snd)
    int64_t rects_holder = 0, rects_others = 0;
};
std::optional<Layout> layout(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                             bool corner);
struct CoreLayout {
    std::vector<Core> work;
    Core snd;
    uint32_t gx = 0, gy = 0;
};
CoreLayout core_layout(int64_t n, std::pair<uint32_t, uint32_t> grid, bool corner);
std::pair<uint32_t, uint32_t> bbox(int64_t n, std::pair<uint32_t, uint32_t> grid = {11, 10});
int64_t span_hops(int64_t gx, int64_t gy);
Segs weight_segments(const WeightLayout& w);

// ---- prices
double ch_blind(double req_bytes, const std::vector<std::pair<double, double>>& pts);
double req_occ(double nbytes, double chb);
double in0_l1_page_cyc(const Cfg& cfg);
// TINY13 (DESIGN.md 2.97): the tt in0 sender's DRAM page issue cycles by page bytes
double in0_tt_page_cyc(double page_bytes);
double in0_page_cyc(const Cfg& cfg);
// {bank: slowdown} of the doors whose responses share a link with another door's (cost1d_kresp.cpp); in the order
// the Python dict has (first flow of each coupled bank)
// f: the program's AICLK on kresp_clock's grid (nullopt: DOOR_REF_BCLK, N14's 1.35 GHz)
std::vector<std::pair<int, double>> door_kresp(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
    std::optional<double> f = std::nullopt);
// the door factor is evaluated (not interpolated: linear interpolation was off by 0.12) on a 0.1 GHz grid: numerics
inline constexpr double KRESP_F_STEP = 0.1;  // GHz (N15)
// the clock door_kresp is evaluated at: f on a KRESP_F_STEP grid within [F_MIN, F_MAX] (N15 kresp_clock)
double kresp_clock(double f);
// PLN2: the grid point at or below (up false) / at or above (up true) f (ch_time_us's door factor between grid points)
double kresp_grid(double f, bool up);
// TRC: the dispatch terms of program_1d (cost1d_dispatch.cpp; the price is max(period, in-replay dispatch))
int64_t n_rects(const std::vector<Core>& cores);
// PLAN1: (rects_holder, rects_others) of the memoised layout; throws std::invalid_argument when it does not fit
std::pair<int64_t, int64_t> layout_rects(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                                         bool corner);
int64_t kernel_ranges(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner);
std::pair<int64_t, int64_t> dispatch_rects(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner);
std::optional<dispatch::Terms> dispatch_terms(const Cfg& cfg, int64_t Nt, int64_t w_tb, const Segs& segs, double f);
// the channel's committed AXI response burst: at most 256 beats of 32 B. The burst size is the AXI limit; the 1.5-burst
// wait it sets was measured by P40 (exabox 238258), DESIGN §2.18 N15
inline constexpr double AXI_BURST = 8192;  // N15: the GDDR channel's burst (256 beats of 32 B)
// N15: cycles an in0 DRAM page block waits at its channel behind the strip door's committed bursts
double in0_door_wait(const Cfg& cfg, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, double f);
double door_fluid(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                  double chb, double ra, double act_row);
struct In1Shape {
    int64_t link = 0, nreq_max = 0;
    double occ = 0, rsz = 0;
};
// BLK (DESIGN.md 2.46): the [N, K] weight's K-strip read (AMM_IN1_TRB8). An in-place DRAM-interleaved [N, K] weight
// read through matmul_block's transpose (trb, tiles not stored transposed), unbatched, tiles a multiple of the DRAM
// alignment (pages n Kt + k + 8 j then sit back to back in one bank): trb8_weight. Each column's K block of ibw = 8 q
// tiles is then 8 reads of q tiles; q = trb8_q(..) when ibw % 8 == 0, the subblock is one column wide (the CB block
// is column-major) and q tiles fit one 16 KB read (K17), else 0 (the tile-by-tile read). Debug hook 1D_TRB8=0: off
bool trb8_weight(const WeightLayout& w);
uint32_t trb8_q(bool weight_ok, uint32_t ibw, uint32_t sw, uint32_t tb);
// DOOR5 (DESIGN.md 2.94): the il tile read's in-flight cap per RISC within a block (AMM_IL_CAP: a read barrier every
// il_cap() reads; 0: off, the default). mode1d_program sets it where a reader's block holds more reads; ILCF2 prices
// its chunks (inert at 0).
uint32_t il_cap();
In1Shape in1_shape(int64_t pcn, int64_t n, int64_t Nt, int64_t ibw, int64_t w_tb, const Segs& segs, bool interleaved,
                   const Cfg* il_cfg = nullptr);
// strad (PLN3, DESIGN.md 2.61): the busiest straddled bank's door time (us; 0: none), see straddled_banks
double ch_time_us(const Cfg& cfg, int64_t ibw, int64_t w_tb, const Segs& segs, double req_bytes, double occ, double f,
                  double act_b, bool lb, double* strad = nullptr);
// PLN3 (DESIGN.md 2.61): the banks whose every reader also reads another bank's segment in the same K block (a slice
// that straddles two strips of different banks): from the slices (pcn) and the strip segments only (no die geometry)
std::array<bool, 8> straddled_banks(int64_t Nt, int64_t pcn, const Segs& segs);
// (core us, channel us, requests of the busiest core); strad: as ch_time_us
std::tuple<double, double, int64_t> in1_block_us(
    const Cfg& cfg, int64_t pcn, int64_t n, int64_t Nt, int64_t ibw, int64_t w_tb, const Segs& segs, double f,
    double act_b, std::optional<double> req_us, bool lb, double* strad = nullptr);
std::pair<int64_t, int64_t> write_link_pages(
    const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner, int64_t Mt,
    int noc);
int64_t out_door_pages(int64_t Mt, int64_t Nt);
// (cycles per output subblock on the writer RISC, cycles of the DRAM doors' write service or 0); cfg / segs / w_tb /
// f: the paced form (nullptr / nullopt / 0: the writer table alone)
std::pair<double, double> out_writer(int64_t Mt, int64_t Nt, double st, double osc, bool dout, int64_t n,
                                     const Cfg* cfg, const Segs* segs, int64_t w_tb, double f);
double readahead_steal(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place,
                       bool corner);
double strip_hol_cyc(const Geo& geo, int64_t Nt, int64_t pcn, int64_t w_tb, const Segs& segs, Place place, bool corner,
                     int64_t ibw);
// the strip reads' static request VC per bank (bank & 3) and AMM_IN1_VCMAP
std::array<int, 8> strip_vcs();
uint32_t strip_vcmap();
std::optional<std::pair<uint32_t, uint32_t>> slots(int64_t nb, bool in0_amm, int64_t ns1, int64_t Mt, int64_t pcn,
                                                   int64_t ibw, int64_t w_tb, int64_t budget, int64_t ocb,
                                                   int64_t atb = 2048);

std::vector<Cfg> candidates(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, int64_t w_tb,
                            std::pair<uint32_t, uint32_t> grid, int64_t budget, const CandKw& kw);
std::pair<double, Terms> simulate(int64_t Mt, int64_t Kt, int64_t Nt, int64_t w_tb, const std::string& fid,
                                  const Cfg& cfg, Io io, double f, const std::string& dtype, const Segs& segs,
                                  double act_cyc);
std::pair<double, Terms> estimate(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid,
                                  const Cfg& cfg, Io io, int64_t w_tb, const Segs& segs, double f_lo, double act_cyc);
double lower_bound(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
                   const std::string& dtype, const Segs& segs);
// IBW round 11 (_mode1d.estimate_req / req_bound): a 1D in-place il config priced with the request-level read
// (il_req.hpp) at clock f, never abandoned: (T us, terms), nullopt when the il price does not apply; and that price's
// whole-run capacity bound at f (choose() refines the il candidates with them; debug hook 1D_ILR=0 turns it off)
std::optional<std::pair<double, Terms>> estimate_req(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype,
                                                     const std::string& fid, const Cfg& cfg, Io io, int64_t w_tb,
                                                     const Segs& segs, double f, double act_cyc);
double req_bound(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid, const Cfg& cfg,
                 Io io, int64_t w_tb, const Segs& segs, double f, double act_cyc);
// _pref: (sender tt, 2 in1 slots, -round(door_fluid), -cores)
std::tuple<bool, bool, int64_t, int64_t> pref(const Cfg& c, int64_t w_tb, const Segs* segs);

struct Choice {
    double t = 0;
    Cfg cfg;
    Terms terms;
};
std::optional<Choice> choose(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dtype, const std::string& fid,
                             Io io, std::pair<uint32_t, uint32_t> grid, int64_t budget, int64_t w_tb,
                             std::optional<double> bound, double act_cyc, const CandKw& kw);

// tt-metal's 1D config key ('1d_in0 g11x6 ibw10 sb2x2 2 acc1') -> (grid, ibw, sub, pcn)
struct TtKey {
    std::pair<uint32_t, uint32_t> grid, sub;
    uint32_t ibw = 1, pcn = 1;
};
std::optional<TtKey> parse_tt(const std::string& key);
Cfg tt_cfg(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& key);

// _mode1d.enabled(): AMM_1D (default "1")
bool enabled();
// _mode1d.plan's search for weight w at M (the cache lives in the Planner): -> the pick or nullopt (outside Mt 2..16,
// nothing fits, or nothing under `bound`). w_interleaved: an in-place tt-metal interleaved weight read tile by tile
// (WeightLayout carries no layout kind: the planner passes false).
// NAT7: th: the activation's tile height (8 / 16: Mt counts th-row tiles, the tt sender, matmul_block); in_sharded:
// an L1-sharded input (the tt sender's TensorAccessor; no amm / dedicated sender)
std::optional<Choice> plan(const WeightLayout& w, const cost::CostEpi& epi, std::optional<uint32_t> cb_room,
                           uint32_t M, bool in_l1, bool out_l1, std::optional<double> bound,
                           bool w_interleaved = false, uint32_t th = 32, bool in_sharded = false,
                           unsigned tiny = 1);  // PK (DESIGN.md 2.103): th < 32: 1 th-row tiles, 2 on 32-row tiles

}  // namespace ttnn::experimental::prim::automatmul::cost1d
