// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _cost2d.py (see cost2d.hpp). Floating-point expressions keep the Python's operation order; parity:
// cpp-op/parity (cost trace replay of estimate / lower_bound / candidates / plan).
//
// What it prices: one 2D multicast program (program_2d: in0 senders in column 0 multicasting along their row, in1
// senders in row 0 multicasting down their column, every core computing a pcm x pcn output block over nb = Kt / ibw K
// blocks, then writing it), and the chooser / chunk planner over those programs. DESIGN §2.4 (the program), §2.18
// (the data-movement mechanisms), §2.32 (the compute pipeline), §2.36-§2.39 (closed forms and planning speed).
//
// Structure of the estimate (estimate() -> simple_at() -> simple_span(); DESIGN §2.37):
// 1. Per-block terms (blk_pre: f-independent shapes and cycle counts; blk_at: the same at AICLK f and in0 duty rho):
//    compute t_blk, in0 page time / latency / issue / multicast d / flag, in1 block read rd1 / own floor / issue /
//    multicast, PF4's response overlap, the writer's per-subblock cycles and the output door.
// 2. The steady period lam = MAX over the program's loops (the in0 sender, the in1 sender, compute, and the CB slot
//    loops that tie each sender to compute). The loops run concurrently, so the slowest one sets the period; within a
//    loop the terms that run one after the other on one RISC or one stream are SUMMED. The period-dependent terms (PF4,
//    RX_S) fall with lam, so lam = Lam(lam) has one root (regula falsi).
// 3. The last compute end C_last = MAX-plus over independent chains: each chain's first block, (nbt - 2) periods at
//    its own rate, its last interval, then one block of compute and the reload; the slot loops' own bounds.
// 4. The span = MAX(C_last, the writer's tail over the last block's subblocks, the output door from the first
//    subblock). period() adds the launch: max(launch floor, span + overhead), and the dispatch-with-binaries floor.
// 5. rho (IN0_CONC: the rows sharing the column cap) is iterated to 0.01 through the closed form.
// Units: constants in AICLK cycles (C_*, RTT_*, WR_*), bytes, B / AICLK (*_BCLK, LINK_B_CLK) or GB/s (*_GBPS); some
// latencies are in us (L_PAGE_*, L_RD_IN1: idle first-response times measured at 1.35 GHz). Per-block terms are in us
// at f: cycles / (f 1e3). The price is in us.
// The clock: estimate() solves f = clk::clock(dtype, fid, busy / (T(f) 1e3)) by clk::solve_clock (tol 5e-4 GHz, 10
// iterations; DESIGN §1.8, §2.0, §2.10). busy = nob x kernel_busy (pair and block cycles x DUTY_K at the FPU duty x
// clk::in0_k, CAL2) + clk::k_dram_b() x DRAM bytes + clk::k_noc_b() x NoC-only bytes (DESIGN §2.72); busy does not
// depend on f, the span does.
// Bounds: lower_bound() (per configuration, DESIGN §2.38), GridLB (per grid) and simple_lb (P8, DESIGN §2.39) are each
// a sum / max of terms a + b / f (a, b >= 0), so the value at F_MAX bounds every clock; their clocked forms take the
// clock at the bound's own activity (clk::fixed_clock). The block recursion (simulate) and the symbolic max-plus step
// (AMM_2D_SCHED) remain as offline tools: debug hook 2D_SIM=1 and a compile-time flag of the check harness.

#include "cost2d.hpp"
#include "dram_door.hpp"  // NAT20: GDDR1's door locality (rm_door_seg_cycles)
#include "../amm_debug.hpp"
#include "../automatmul_program_config.hpp"  // NWT-3: BL1_*

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <cmath>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <numeric>
#include <unordered_map>
#include <set>
#include <stdexcept>

#include <tt_stl/assert.hpp>

#include "clock.hpp"
#include "cost2d_internal.hpp"
#include "cost_bands_internal.hpp"  // PV: the 3-kernel launch (T_LAUNCH_CYC, the empty program's points)
#include "noc.hpp"
#include "../amm_lock_scheme.hpp"
#include "il_req.hpp"
#include "plan_pool.hpp"  // PLAN2
#include "../amm_hw.hpp"

namespace ttnn::experimental::prim::automatmul::cost2d {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NEG = -INF;

// _cost2d.C (defaults; AMM_2D_NOC on). Provenance per constant below; "register" = fp_model/CONSTANTS_REGISTER.md
// (N1, 2026-11-24), which classes each one PHYS / MECH (one mechanism, isolated) / COMP (lumped or fitted).
namespace C {
// F_MAX 1.35 GHz: the AICLK cap. Spec: firmware AICLK limit (CAT CLK-1), DESIGN §1.8.
// FLOOR_A 3.23 us + FLOOR_B 0.0384 us / core: the traced launch floor of an empty program_2d-shaped program (period's
// lower edge). Measured: MEAS_dm s6 (empty-program trace), DESIGN §1.10.
// OVH_A 1.5 us + OVH_B 0.0016 us / core: the per-op overhead above the kernel span. Measured: MEAS_dm s6 (busy-spin
// kernels, 1.49-1.67 us); kept as the 2D / 1D term, not re-derived since (DESIGN §2.18 BSM, §4 BSM-6).
constexpr double F_MAX = 1.35, FLOOR_A = 3.23, FLOOR_B = 0.0384, OVH_A = 1.5, OVH_B = 0.0016;
// L_PAGE_DRAM 0.43 us: idle first response of a 2 KB DRAM page (hops + DRAM latency + issue). Measured: MEAS_dm s4
// (lone page 576-625 cycles), s10.6. A time in us, not cycles.
// L_PAGE_L1 0.37 us: first response + barrier of an L1 page block. FITTED: the intercept of block = 500 + 34 x pages
// (MEAS_dm s10D); register COMP.
// C_PG_L1 34 cycles / page: the amm in0 sender's issue loop per L1 page (its counter walk). Measured: MEAS_dm s10D,
// N1 disassembly (C_ISS in0_amm 34), DESIGN §2.18 (N14: tt's own sender is 44.7, not priced here).
// C1_BCLK 180 / C1_BCLK_8 164 B / AICLK: the aggregate page rate of all column-0 NoC1 in0 readers at 10 / 8 grid rows
// (c1_bclk interpolates). Measured lumped cap: MEAS_dm s5 (177-182, constant in B/clk over two clocks); register COMP.
// The transposed in1 readers share the same cap (DESIGN §2.4 PF).
constexpr double L_PAGE_DRAM = 0.43, L_PAGE_L1 = 0.37, C_PG_L1 = 34.0, C1_BCLK = 180.0, C1_BCLK_8 = 164.0;
// CH_PG_GBPS 54.5 GB/s / channel: in0 bank-balance cap (8 x 54.5 x balance) and an in0 page's channel service in
// in1_req_us. Measured lumped: MEAS_dm s2 run A, median channel of placement-blind readers; register COMP. (FIT2 piece 6:
// the derived 62.7 measured slower picks, kept; DESIGN §2.48.)
// L_RD_IN1 0.32 us: first response + barrier of an in1 strip-row block. FITTED: MEAS_dm s2 run B intercept (328-482
// cycles); register COMP. A time in us.
// C_REQ1_ALONE 52.8 cycles / request: an in1 strip-row request with no in0 DRAM stream. Measured: W8 job 221532
// ((I1_RD + I1_BAR - L) / 64), W8c 53.0, MEAS_dm s2B 50; DESIGN §2.4 (IN1_CH_SHARE).
// CH0_GBPS 65.6 GB/s: busiest-bank occupancy per request byte. Measured: MEAS_dm s2B (CH0). Each request holds its bank
// for the larger of its bytes at CH0_GBPS and the door's measured per-read floor (door_req_ns; FIT2, DESIGN §2.48:
// replaces REQ_A_NS 5 ns, MEAS_dm s2A's affine intercept, FITTED). Used by the il strip shape always, and by the strip
// shape only under AMM_DEBUG=CMO=0 (else the door model, in1_door_us; DESIGN §2.32 CMO-3 round 4).
constexpr double CH_PG_GBPS = 54.5, L_RD_IN1 = 0.32, C_REQ1_ALONE = 52.8, CH0_GBPS = 65.6;
// H_WRONG 27 hops: the path reservation of a multicast from the wrong corner of the 17 x 12 torus (16 + 11).
// Measured: MEAS_dm s3 (705-714 cycles / 16 KB), N1 probe P6 (wrong corner 27 hops, priced within 1 %); DESIGN §2.4,
// §2.18 (Multicast).
constexpr double H_WRONG = 27;
// Q_RD 48: reads outstanding before a reader's issue waits for landings (IN1_PACED, seg0's t_end). Measured lumped:
// MEAS_dm s10A (no stall alone up to 128, stalls at 35-66 on a saturated path); register COMP; DESIGN §5 C15.
// FITTED in effect; PRV-3 (DESIGN §2.45): the per-path derivation (in1_paths' q_frac) is behind debug hook 2D_QPATH=1.
// MC_RESP_SLOW 1.0: multicast slowdown while the sender's own responses land: neutral. Measured: MEAS_dm s10B.
// C_ISS0_BLK 106 cycles / segment: the amm in0 sender per issued page segment (trid, flush, loop). Measured in situ:
// W4d2, MEAS_dm s16 (106 + 34 / page); DESIGN §2.4 (Issue costs).
// C_LOOP0 200 cycles / K block: the in0 sender loop outside reads and multicast (flag, push, reserve, barrier and
// semaphore checks). Measured in situ: W4d2 zones (318 with 4 zone marks -> ~200); re-checked PF2 (106 + 48 x 34 +
// 200 = 1938 vs 1930-1975 zoned, DESIGN §2.4 PF2). Also the transposed in1 sender's loop (PF2), not the untransposed
// one (DESIGN §3).
// IN0_WARM 0.05: the duty iteration's start above the last clock's rho (simulate path only; solver speed, not a cost).
constexpr double Q_RD = 48, MC_RESP_SLOW = 1.0, C_ISS0_BLK = 106.0, C_LOOP0 = 200.0, IN0_WARM = 0.05;
// MC_RX_S 0.13: an in0 row multicast's slowdown per unit overlap with an in1 column multicast landing in the same
// receivers (and the reverse, transposed). FITTED: the median of in-situ ratios 0.11-0.24 (W4 / W4d / W4d2 zones);
// register COMP; DESIGN §2.4 (MC_RX_S replaces MC_2S).
// C_ISS1_BLK 270 cycles / block + C_ISS1_REQ 30 cycles / request: the in1 sender RISC's issue. Measured: MEAS_dm s10B
// (I1_ISS, includes ~20-40 cycles of zone overhead; 22-40 per request); DESIGN §2.4 (Issue costs).
// MC_COL_A 265 cycles + MC_COL_PKT 270 cycles / 16 KB: the in1 column multicast (data reservation + flag + push, ready
// wait excluded; then per linked 16 KB packet), normalised to the 7-destination measurement. Measured in situ: W5
// (linked 470 + 270 minus ~205 ready wait, CATALOG W5-2; MC_COL_PKT = NOC-21's 267 within 1 %); register COMP / MECH.
constexpr double MC_RX_S = 0.13, C_ISS1_BLK = 270.0, C_ISS1_REQ = 30.0, MC_COL_A = 265.0, MC_COL_PKT = 270.0;
// C_BLK_1 / 2 / 4 150 / 330 / 390 cycles: fixed compute cost per K block by subblock tiles (pack + handshake drain).
// Measured: MEAS_cp s4 (137-163 / 320-340 / 385-396). C_BLK_FB_1 / 2 / 4 60 / 130 / 75: the same with AMM_FASTBLK at
// nb > 2. FIT2 (DESIGN §2.48 piece 7, FIT2c's probe, exabox 289682 QB2 p03t06 d0, the op's own compute zones: the block
// boundary gap less the in-block gap, HiFi2 ibw 8): 95 / 97 / 79 / 80 at 1 / 2 / 3 / 4 tiles (K, stamped; was MEAS_cp
// s10's 60 / 130 / 75 with 3 tiles their mean [A]). Default: 95 at 1 tile (piece 13), s10's 130 / 102.5 / 75 at 2-4;
// debug hook 2D_CBLK=1 prices all four stamps, 2D_CBLK=old s10's 60 too (A / B).
constexpr double C_BLK_1 = 150.0, C_BLK_2 = 330.0, C_BLK_4 = 390.0, C_BLK_FB_1 = 95.0, C_BLK_FB_2 = 97.0, C_BLK_FB_3 = 79.0;
constexpr double C_BLK_FB_1_OLD = 60.0, C_BLK_FB_2_OLD = 130.0, C_BLK_FB_4_OLD = 75.0, C_REM_SWITCH_OLD = 60.0;
// C_NOCW 100 cycles / K block: compute slowdown while NoC writes land in the core's L1 (L1 port shared with unpack /
// pack); multicore programs only. Measured: MEAS_cp s4's direct probe, +90 per K block with one landing stream, 95-113
// with two (in0 and in1: 100); PRV (DESIGN §2.42) retagged it from "measured lumped / COMP".
// C_REM_SWITCH: the two re-programs around a remainder subblock per subblock row and K block. FIT2 (piece 7): 0, K
// (stamped, 289682: a 1 x 4 + 1 x 3 row costs 1636 cycles against its subblocks' periods 1037 + 781, no switch cost
// visible), priced only with 2D_CBLK=1; default 60, an unmeasured prediction [NM] (DESIGN §2.12).
constexpr double C_BLK_FB_4 = 80.0, C_NOCW = 100.0, C_REM_SWITCH = 0.0;
constexpr double C_POP = 20.5;  // CMO (_cost2d C_POP): one partials handshake on the unpack thread [M] exabox 267377 / 267397
// IN0_PFCAP 32 / IN0_PFMIN 48 pages: the amm in0 sender's prefetch split (32 pages before the multicast, the rest after
// the flag; only DRAM blocks above 48 pages). A kernel setting chosen by A/B: W5, DESIGN §2.4 (PFCAP).
constexpr uint32_t IN0_PFCAP = 32, IN0_PFMIN = 48;
// MC_COL_RX 18 cycles / 16 KB: the column multicast's extra while the in0 row multicast lands in the same receivers
// (MC_COL_X). Measured in situ: W4d late-issue runs; register COMP; DESIGN §2.4.
constexpr double MC_COL_RX = 18.0;
// RTT_W_DRAM_CYC 389 cycles + C_WPG 48 cycles / page: the idle subblock write round trip and the write issue per 2 KB
// page (MEAS_dm s1: 389 + 47.4 x pages); used with the routed output (ISR-7) in place of the writer table.
// WR_DOOR_CYC 45.8 cycles / 2 KB page: a DRAM write door's ingest, in AICLK cycles. Measured: N14 (one door 45.7-45.8
// cycles per page, W1 replicated on p04t03; the GDDR-time form fits only at 1.35 GHz), DESIGN §2.18 N14, §2.25 ISR-7.
// The default; PWR's per-packet probe form (noc::wr_door_cyc) is held behind debug hook WRDOOR=1 (DESIGN §2.33
// round 16).
constexpr double RTT_W_DRAM_CYC = 389.0, C_WPG = 48.0, WR_DOOR_CYC = 45.8;  // ISR-7 (_cost2d C)
// Derived: 32 data flits of 64 B + 1 header flit, one flit per link cycle (NOC-1); DESIGN §2.25 ISR-7d.
constexpr double WR_FLIT_CYC = 2048.0 / 64.0 + 1.0;  // ISR-7d (_cost2d C): a 2 KB page passing through a link
// Measured: exabox 257781, the last K block's reload 113 / 113 / 109 cycles per tile shorter with bf16 partials
// (DESIGN §2.25 ISR-7).
constexpr double RELOAD_D16_SAVE = 113.0;                                  // ISR-7 (_cost2d C)
// AMM_2D_OUT_LINKS (_cost2d C["OUT_LINKS"], default 1; 0 = the writer table, an A/B hook)
// (an environment switch, not a _debug.py hook; DESIGN §2.25 ISR-7, §4 INT-1). PRV (DESIGN §2.42): re-read once per
// debug::set generation, per thread, so reset_caches() (which starts a new generation) picks up a change, as the
// AMM_1D_* switches; it was read once per process.
inline bool out_links() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool v = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        const char* e = std::getenv("AMM_2D_OUT_LINKS");
        v = !(e && std::string(e) == "0");
        gen = g;
    }
    return v;
}
// AMM_2D_NOC: from _noc's mechanisms (Derived from noc.hpp's constants; DESIGN §2.18 N1, which replaced the fitted
// MC_RESP_Q 32 / MC_RESP_PG 52 and the in-situ multicast constants)
// the first 16 KB packet of a path-reserved multicast without its hop term: flits + PKT_GAP + PR_FIX (noc::mc_packet)
double MC_PR_CYC() { return noc::mc_packet(16384, 0, 1); }
constexpr double MC_PR_HOP = noc::PR_HOP;  // path-reservation round trip per hop, 16.06 cycles (NOC-19, N1 probe P6)
// each further linked 16 KB packet: its flits + the inter-packet gap (NOC-21)
double MC_PKT_CYC() { return double(noc::flits(16384)) + noc::PKT_GAP; }
constexpr double MC_PKT_DEST = noc::ACK;  // per destination and packet of a non-posted multicast, 0.9 (NOC-21)
// a small packet (semaphore increment, flag): 104 cycles, NOC-29's 1-4 KB one-destination packet, borrowed for the
// 4 B semaphores [A] (register)
constexpr double PKT_CYC = noc::SMALL_PKT;
constexpr double LINK_B_CLK = noc::LINK_B;  // a NoC link / core port moves one 64 B flit per AICLK (NOC-1)
// the amm in0 sender's issue per page, 34 cycles: the compiled loop's CMD_CTRL poll + 5 register writes (N1
// disassembly; DESIGN §2.18 "Issue cost per request")
double C_ISS0_PG() {
    static const double v = noc::c_iss("in0_amm");  // (a constant table entry: read once)
    return v;
}
}  // namespace C

constexpr bool JUMP = true;  // simulate's steady-state jump (exact extrapolation once the state repeats; DESIGN §2.4)
// n = 1..14; 12-14 (CMO round 5): the same _noc.Sim on the die of the first n columns (_cost2d.R0_BCLK)
// The aggregate 2 KB page rate (B / AICLK) of n row-0 NoC0 readers: door-row / reader-column link sharing. Derived:
// offline _noc.Sim in mm2d_in0_sender's page order (fp_model/pf/simtab.py), within 2 % from 0.9 to 1.35 GHz; checked
// against device: 240 vs 218-238 for 11 readers (MEAS_dm s2), 239 / 245 for 11 / 12 (270143). DESIGN §2.4 PF
// (IN1_R0AGG), §2.32 round 5.
constexpr std::array<double, 14> R0_BCLK{51.3,  102.4, 153.6, 183.7, 192.3, 202.0, 209.4,
                                         208.1, 231.2, 231.9, 240.2, 241.0, 238.2, 249.8};
constexpr double TIE = 5e-4;  // tie band: prices within 1 + TIE decide by preference (pref); DESIGN §2.0 (Ties)

}  // namespace

// the helpers _mode1d's price shares (declared in cost2d_internal.hpp)
namespace internal {

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// fidelity phases per MVMUL (Spec: the ISA's fidelity passes)
int phases(const std::string& fid) {
    return fid == "LoFi" ? 1 : (fid == "HiFi2" ? 2 : (fid == "HiFi3" ? 3 : 4));
}
// NAT14 (NAT7-2): the FPU's MVMUL cycles of one tile pair, the TDP duty's numerator. A 32-row in0 tile: 4 face pairs x
// 4 cycles (8-row groups) = 16 per fidelity phase. An in0 tile of <= 16 rows (th 8 / 16) is llk_math_matmul.h's 16x32
// in0 class: 8 MVMULs per fidelity phase for both heights (Spec: llk; TINY2's one-core probe QB2 292943: th8 / th16
// 11.05 / 12.05 cycles per pair per phase = 8 MVMULs + the partial-face turnaround). DESIGN §2.78.
int mv_pair_cycles(const std::string& fid, uint32_t th, int64_t tw) { return (th < 32 || tw < 32 ? 8 : 16) * phases(fid); }

// The last K block's reload of the fp32 partials (L1 accumulation), cycles by output tiles per core. Measured:
// MEAS_cp s4 (758 / 1730 / 4725 at 8 / 16 / 32 tiles, 1x4 subblocks) and s12 (8086 at 48 tiles, bf8 LoFi 1x4, W4b job
// 219387; bf16 HiFi4 7980), linear between; DESIGN §2.4 Cost model. Beyond 48 tiles the last measured segment
// extended (210 per tile), as the clock contour's end segments: an assumption until a point above 48 is measured. PRV
// (DESIGN §2.42): was 148 per tile beyond 32, an extrapolation the 48-tile point refutes (7093 vs 8086 measured).
double reload_cycles(int64_t tiles, bool dst16) {
    if (dst16) {  // ISR-7 (_cost2d RELOAD_D16_SAVE): bf16 partials reload 113 cycles per tile faster [M] exabox 257781
        return std::max(0.0, reload_cycles(tiles, false) - C::RELOAD_D16_SAVE * double(tiles));
    }
    if (tiles >= 48) {
        return 8086.0 + (8086.0 - 4725.0) / 16.0 * double(tiles - 48);
    }
    static const std::array<std::pair<double, double>, 5> pts{
        {{0, 0.0}, {8, 758.0}, {16, 1730.0}, {32, 4725.0}, {48, 8086.0}}};
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto [t0, r0] = pts[i];
        const auto [t1, r1] = pts[i + 1];
        if (tiles <= t1) {
            return r0 + (r1 - r0) * (double(tiles) - t0) / (t1 - t0);
        }
    }
    return 0.0;
}

// The fixed compute cycles per K block by subblock tiles (C_BLK_* / C_BLK_FB_*; MEAS_cp s4 / s10): with AMM_FASTBLK
// (nb > 2) the partials CB is reserved once and the per-block drain goes (DESIGN §2.4 FASTBLK). power: the TDP
// activity keeps the base cycles (FB_POWER_SAME, MEAS_cp s11: the removed drain becomes a wait at the same power).
// 3 tiles (FIT2c, DESIGN §2.48): without FASTBLK the block's drain ends with its last subblock's pack, so a 3-tile
// subblock's block costs the 2-tile value plus one more tile of the pack thread, pack_sub_cycles(3) - (2) = 40 (D; CMO
// 267377 / 267397 stamps the drain's steps 1 x 2 -> 1 x 3 -> 1 x 4 at +44 / +35 against the pack's +40 / +41). With
// FASTBLK the 3-tile value stays the mean of the 2- and 4-tile values [A]: CMO's probe puts the FASTBLK block at
// nsub x period within 0-40 cycles for 2-4 tiles alike, against MEAS_cp s10's 130 / 75; open (§4 FIT2c-1).
double pack_sub_cycles(int64_t tiles, bool dst16);
// FIT2 piece 7: debug hook 2D_CBLK (_debug.py): "1" prices FASTBLK's block and the remainder switch at FIT2c's stamped
// constants; default "0", the earlier ones (MEAS_cp s10, the [NM] 60): the stamped ones moved QB2 picks 1-3 % slower on
// device (exabox 290810, DESIGN §2.48 FIT2 piece 11, §4 FIT2-2), so they stay an A / B arm until the 2D block model
// that reads them is right
// FIT2 piece 13: the 1-tile FASTBLK block at its stamped 95 by default (2D_CBLK unset / "0"): alone it moves two picks,
// both measured faster (Galaxy tra_m128_k4096 prep 1 x 1 -> 1 x 3 pad, exabox 290811: 25.881 -> 25.766 us; QB2
// trb_m1024 in place 1 x 1 pcn 5 -> 1 x 3 pcn 6, 290810 d0: 155.23 -> 154.57); "old" prices it at MEAS_cp s10's 60 too
// NOB1 (DESIGN.md 2.110, planning time): 2D_CBLK read once per debug::set generation, per thread (as out_links); the
// grid bounds called these per grid (a hook map lookup each)
namespace {
const std::string& cblk_hook() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local std::string v;
    if (const uint64_t g = debug::generation(); g != gen) {
        v = debug::get_or("2D_CBLK", "0");
        gen = g;
    }
    return v;
}
}  // namespace
bool cblk_measured() { return cblk_hook() == "1"; }
double cblk_fb1() { return cblk_hook() == "old" ? C::C_BLK_FB_1_OLD : C::C_BLK_FB_1; }
double rem_switch() { return cblk_measured() ? C::C_REM_SWITCH : C::C_REM_SWITCH_OLD; }
// the least FASTBLK block over subblock sizes (the lower bounds' c_blk)
double cblk_fb_min() {
    return cblk_measured() ? std::min({C::C_BLK_FB_1, C::C_BLK_FB_2, C::C_BLK_FB_3, C::C_BLK_FB_4})
                           : std::min({cblk_fb1(), C::C_BLK_FB_2_OLD, C::C_BLK_FB_4_OLD});
}

double c_blk(int64_t tiles_per_sub, int64_t nb, bool power = false) {
    const int64_t t = std::max<int64_t>(1, std::min<int64_t>(4, tiles_per_sub));
    if (nb > 2 && !power) {  // FASTBLK (FB_POWER_SAME: the power path keeps the base cycles)
        if (!cblk_measured()) {
            return t == 1 ? cblk_fb1() : (t == 2 ? C::C_BLK_FB_2_OLD : (t == 3 ? (C::C_BLK_FB_2_OLD + C::C_BLK_FB_4_OLD) / 2 : C::C_BLK_FB_4_OLD));
        }
        return t == 1 ? C::C_BLK_FB_1 : (t == 2 ? C::C_BLK_FB_2 : (t == 3 ? C::C_BLK_FB_3 : C::C_BLK_FB_4));
    }
    if (t == 3) {
        return C::C_BLK_2 + pack_sub_cycles(3, false) - pack_sub_cycles(2, false);
    }
    return t == 1 ? C::C_BLK_1 : (t == 2 ? C::C_BLK_2 : C::C_BLK_4);
}

// The kernel's TDP activity in busy core-cycles: per core the pair cycles, the per-block cycles (c_blk + C_NOCW) and
// the reload, weighted by clk::duty_k at the FPU duty d = MVMUL cycles (mv_pair_cycles: 16 x phases per pair at 32 rows,
// 8 x phases at th 8 / 16, NAT14) / those cycles: power per
// busy cycle rises with FPU duty (DUTY_K, MEAS_cp s9 / s12; DESIGN §1.8, §2.0 Clock, §2.10). Note: c_blk is called with
// power = false here, so FASTBLK's cycles enter at nb > 2. CAL2 (DESIGN §2.72): x clk::in0_k of the activation's format
// (atb: its bytes per 32-row page).
bool blkmax_enabled();
double unpack_pair_cycles(int64_t sh, int64_t sw, uint32_t w_tb, bool mmb);
double kernel_busy(const std::string& dtype, const std::string& fid, int64_t sh, int64_t sw, int64_t pcm, int64_t pcn,
                   int64_t Kt, int64_t nb, double cyc, double rl_cyc, int64_t cores, double atb, uint32_t th, int64_t tw = 32) {
    double cyc_blk = c_blk(sh * sw, nb) + C::C_NOCW;
    if (blkmax_enabled() && nb > 0) {
        // FIT4 (2D_BLKMAX): the busy cycles follow the block's corrected cycles: the fixed work hidden in the unpack
        // thread's slack adds none (CAL2's blk probe, 2026-12-18: block cycles draw as busy FPU cycles, flat in nb)
        const double pb = double(pcm * pcn) * double(Kt / nb);
        cyc_blk = std::max(0.0, pb * unpack_pair_cycles(sh, sw, dtype == "bf16" ? 2048u : 1088u, false) + cyc_blk -
                                    pb * cyc);
    }
    const double per_core = double(pcm * pcn * Kt) * cyc + double(nb) * cyc_blk + rl_cyc;
    const double d = double(mv_pair_cycles(fid, th, tw) * pcm * pcn * Kt) / per_core;  // (NAT8: tw 16, 8 MVMULs)
    // (TINY4, DESIGN.md 2.78 (b): th < 32 at the th-row pair's measured power per busy cycle, by duty and subblock class)
    return double(cores) * per_core * clk::duty_k_th(dtype, fid, d, th, clk::sub_class(sh, sw), false) *
           clk::in0_k(atb / 1024.0);
}

// Cycles per tile pair of the matmul in the K loop: max(unpack, MVMUL) + the per-subblock call spread over its pairs
// (hw::mm_pair_cycles is the same form; FIT2c, DESIGN §2.48). MVMUL: 4 face pairs x 4 cycles x phases (Spec: ISA, 8-row
// groups). Unpack of the weight tile 17 (bf16) / 16 cycles (Measured: exabox_llk p5 one-core probe, MEAS_cp s7); +9 for
// one-column subblocks (re-unpack of the activation per pair; p5, MEAS_cp s7 measures +4.5 / +6.9 / +11.9 by format).
// matmul_block with sw < sh reuses the weight tile down the column and unpacks the activation per pair: 16 + 9 / sh
// (the same +9 re-unpack, once per sh pairs; D). The call: hw::C_SUB_CALL 16 cycles per subblock (Dst acquire, the
// commit's math-idle stall, Dst flip and address; K, stamped: CMO 267377 / 267397 one-core probe, math per subblock =
// pairs x pair + 14-18 for every shape, kd 1-16, 1 x 1-8 / 2 x 2-4); matmul_block (tt-metal's LLK, one MOP per tile)
// also hw::C_MMB_PAIR 2.2 per pair (K, stamped: mm_fast.h's one-core probe, matmul_block vs the row MOP: HiFi2
// 34.3-34.9 vs 32.1-32.6, HiFi4 66.3 vs 64.1; CMO's 2 x 1 / 4 x 1 subblocks 2.25-2.5 per pair). Replaces the p5
// least-squares per-call terms 0.1 + (4 / kd)(4 / sw) and 2.2 + (3.5 / kd)(4 / sw), unpack 16 + 10 / sh (F).
// mmb (NWT R2): transposed in1 tiles run matmul_block whatever the subblock shape (the row loop does not transpose).
// NAT8 (DESIGN §2.73): tw = 16, a 32x16 weight tile (matmul_block on the LLK's in1 32x16 MOP, llk_math_matmul.h
// matmul_configure_mop is_in1_32x16): the output tile is 2 faces, so 4 row groups x 1 column face x 2 K faces = 8
// MVMULs per phase (half of 16, the hardware's count, not a fit). The in1 tile's SrcA unpack (one UNPACR of 2 faces,
// llk_unpack_AB_matmul.h) keeps the measured 16 / 17 cycles of a 4-face tile, a bound: the measurement does not split
// them into per-tile and per-datum parts, and the device shows the per-tile part dominates (exabox 292040 QB2, 1D 1 x 1
// subblocks, M 512 K = N 4096 bf8 HiFi2: 212.7 us measured against 157.9 priced with half the unpack). The activation's
// re-unpack (+9, 16 + 9 / sh) is of the 32x32 in0 tile, as before. w_tb: the 32 x tw tile.
double mm_pair_cycles(int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb, int64_t kdepth, bool mmb = false,
                      int64_t tw = 32) {
    const double mv = double(4 * 4 * phases(fid) * tw / 32);
    const double ua = int64_t(w_tb) * 32 / tw >= 2048 ? 17.0 : 16.0;
    const double call = hw::C_SUB_CALL / double(std::max<int64_t>(1, sh * sw * kdepth));
    if (!mmb && sw >= sh) {
        const double un = ua + (sw == 1 ? 9.0 : 0.0);
        return std::max(un, mv) + call;
    }
    const double un = sw >= sh ? (ua + (sw == 1 ? 9.0 : 0.0)) : 16.0 + 9.0 / double(sh);
    return std::max(un, mv) + hw::C_MMB_PAIR + call;
}

// FIT4 (DESIGN.md 2.48, FIT2-2): the unpack thread's cycles per pair (mm_pair_cycles' un: the weight tile's unpack, + 9
// re-unpacking the activation for one-column subblocks; matmul_block with sw < sh 16 + 9 / sh)
double unpack_pair_cycles(int64_t sh, int64_t sw, uint32_t w_tb, bool mmb) {
    const double ua = w_tb >= 2048 ? 17.0 : 16.0;
    if (sw >= sh) {
        return ua + (sw == 1 ? 9.0 : 0.0);
    }
    return mmb ? 16.0 + 9.0 / double(sh) : ua;
}
// HELD (coordinator, 2026-12-18): default off; debug hook 2D_BLKMAX=1 opts in (A / B). It lands jointly with the misses
// the old constants carried (DESIGN.md section 4 FIT4-1)
bool blkmax_enabled() {  // (NOB1: read once per debug::set generation, per thread)
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_BLKMAX", "") == "1";
        gen = g;
    }
    return on;
}
bool cmo_enabled();
double pair_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb, int64_t kdepth,
                   bool mmb, uint32_t th, int64_t tw);
// FIT4: a K block's compute. The per-block fixed work (c_blk: FASTBLK's boundary pops and waits; C_NOCW: the landing NoC
// writes on the L1 port) is the unpack and pack threads'; the math thread runs its pairs back to back while the unpacker,
// faster per pair, absorbs it in its slack. So where the math binds the block is max(the math chain, the unpack chain +
// that work); where the pack binds (CMO) the sum as before. 291308 zones: the block period 12.42 k (P, 384 pairs at
// 32.33) / 10.85 k (R, 336 at 32.29) = the pairs alone; c_blk + C_NOCW (175-202) not visible
double blk_compute_cycles(const std::string& dtype, int64_t pairs, double cyc, int64_t sh, int64_t sw, const std::string& fid,
                          uint32_t w_tb, int64_t kdepth, bool dst16, bool mmb, double fixed, bool on, uint32_t th, int64_t tw) {
    const double math = double(pairs) * cyc;
    // (NAT7: tiny tiles: their pair, hw::mm_pair_cycles(th, ...), is already max(unpack, MVMUL); no split of the fixed work)
    if (!on || th < 32 ||
        (cmo_enabled() && pack_sub_cycles(sh * sw, dst16) >
                              double(sh * sw * kdepth) * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth, mmb, th, tw))) {
        return math + fixed;
    }
    return std::max(math, double(pairs) * unpack_pair_cycles(sh, sw, w_tb, mmb) + fixed);
}

// 1x1 subblocks: the 1x4 pair cost + the measured in-place extra of a 1x1 over a 1x4 subblock per (dtype, fid)
// (Measured: MEAS_cp s2 MB-1a), with the per-block cost moved out of that difference over MB-1a's 32 x kdepth pairs
// (register: the normalisation, [D]). Other shapes: mm_pair_cycles.
double pair_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                   int64_t kdepth, bool mmb, uint32_t th, int64_t tw) {
    if (th < 32) {  // NAT7: tiny activation tiles (matmul_block on th-row tiles; the tiny-tile pair of BANDS / sparse)
        // (th < 32 with tw 16 is refused before planning: matmul_io / native_matmul)
        const Fidelity fe = fid == "HiFi4" ? Fidelity::HiFi4 : (fid == "HiFi2" ? Fidelity::HiFi2 : Fidelity::LoFi);
        // + the 1D / 2D programs' matmul_block call (TINY4: hw::C_TINY_MMB_CALL per call of sh x sw pairs)
        return hw::mm_pair_cycles(th, uint32_t(sh), uint32_t(sw), fe, w_tb, uint32_t(kdepth), false) +
               hw::C_TINY_MMB_CALL / double(std::max<int64_t>(1, sh * sw));
    }
    if (mmb) {  // NWT R2: the 1x1 table below was measured on the row loop's binaries; matmul_block is priced as such
        return mm_pair_cycles(sh, sw, fid, w_tb, kdepth, true, tw);  // (NAT8: tw 16 is always matmul_block)
    }
    static const std::map<std::pair<std::string, std::string>, double> m1x1{
        {{"bf8", "LoFi"}, 10.69}, {{"bf4", "LoFi"}, 6.26},   {{"bf8", "HiFi2"}, 3.46},
        {{"bf16", "HiFi2"}, 3.32}, {{"bf16", "HiFi4"}, 3.14}, {{"bf8", "HiFi4"}, 3.27}};
    if (sh * sw == 1) {  // P7: the table looked up only for 1x1 subblocks, the last (dtype, fid) kept per thread
        thread_local std::string last_dt, last_fid;
        thread_local const double* last = nullptr;
        thread_local bool have = false;
        if (!have || last_dt != dtype || last_fid != fid) {
            auto it = m1x1.find({dtype, fid});
            last = it != m1x1.end() ? &it->second : nullptr;
            last_dt = dtype;
            last_fid = fid;
            have = true;
        }
        if (last) {
            const double base = mm_pair_cycles(1, 4, fid, w_tb, kdepth) + c_blk(4, 0) / double(32 * kdepth);
            return base + *last - c_blk(1, 0) / double(32 * kdepth);
        }
    }
    return mm_pair_cycles(sh, sw, fid, w_tb, kdepth);
}

// CMO (DESIGN.md 2.32, _cost2d PACK_SUB_D32 / PACK_SUB_D16): the pack thread's cycles per Dst section (one subblock) by
// tiles: the empty section handoff plus the packer per tile, fp32 / bf16 partials [M] exabox 267377 (AMM_SKIP_MM)
double pack_sub_cycles(int64_t tiles, bool dst16) {
    static constexpr std::array<double, 4> D32{86.0, 111.0, 151.0, 192.0};
    // (bf16: 1-6 and 8 tiles measured; 7 tiles 207.5 is the mean of the 6- and 8-tile values)
    static constexpr std::array<double, 8> D16{86.0, 103.0, 126.0, 143.0, 163.0, 183.0, 207.5, 232.0};
    if (dst16) {
        return D16[size_t(std::max<int64_t>(1, std::min<int64_t>(8, tiles)) - 1)];
    }
    return D32[size_t(std::max<int64_t>(1, std::min<int64_t>(4, tiles)) - 1)];
}

// CMO: one subblock's steady-state period: the slower of the math (pair_cycles per pair) and the pack thread
// CMO debug hook AMM_DEBUG=CMO=0 (C++ and _pyref): the price before CMO (math only per subblock, no handshake), A / B only
// (PSF: the hook read once per debug::set generation, per thread)
bool cmo_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        // Debug hook CMO (_debug.py): CMO=0 prices as before CMO (math only per subblock, no handshake, the strip
        // read's bank occupancy instead of the door model); default on (DESIGN §2.32).
        on = debug::get_or("CMO", "") != "0";
        gen = g;
    }
    return on;
}

// NAT8 (DESIGN §2.73): with 32x16 tiles (tw 16) the pack thread is bounded by its 32x32-tile time per tile (a 2-face
// tile's pack moves half the datums of a 4-face one, at most its time: an upper bound, no fitted split of the measured
// section cost into per-face and per-tile parts)
double sub_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb, int64_t kdepth,
                  bool dst16, bool mmb, uint32_t th, int64_t tw) {
    // (NAT7: tiny tiles keep the 32-row pack bound per tile [A]: the packer moves th / 32 of the bytes, so it
    // over-prices the pack-bound subblocks only)
    const double m = double(sh * sw * kdepth) * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth, mmb, th, tw);
    return cmo_enabled() ? std::max(m, pack_sub_cycles(sh * sw, dst16)) : m;
}

double eff_pair_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                       int64_t kdepth, bool dst16, bool mmb, uint32_t th, int64_t tw) {
    return sub_cycles(dtype, sh, sw, fid, w_tb, kdepth, dst16, mmb, th, tw) / double(sh * sw * kdepth);
}

// CMO: without AMM_FASTBLK and with L1 accumulation, the unpack thread's partials pops (C_POP each) beyond the window
// of the subblocks still in flight (2 periods math-bound, 4 pack-bound) delay the next block
// (C_POP measured, 267377 / 267397; the window counts are buffer counts: the math's current + the unpacker's queued
// subblock, plus the two committed Dst halves when the pack binds. DESIGN §2.32. Used by the 1D price only.)
double handshake_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                        int64_t kdepth, int64_t nsub, bool dst16, bool mmb, int64_t tw) {
    if (!cmo_enabled()) {
        return 0.0;
    }
    const double M = double(sh * sw * kdepth) * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth, mmb, 32, tw);  // (32-row pair, as before NAT7)
    const double P = pack_sub_cycles(sh * sw, dst16);
    const double T = std::max(M, P);
    return std::max(0.0, double(nsub - 1) * C::C_POP - (P > M ? 4.0 : 2.0) * T);
}

// A configuration's mean cycles per pair: a remainder subblock (REM_SUB) prices its r columns at the 1 x r cost and the
// rest at 1 x sw, plus C_REM_SWITCH (60, [NM]) per subblock row and K block spread over the pairs (DESIGN §2.12)
double cfg_pair_cycles(const std::string& dtype, const Cfg& cfg, const std::string& fid, uint32_t w_tb, int64_t kdepth) {
    // CMO: the pack bound
    const double cyc = eff_pair_cycles(dtype, cfg.sh, cfg.sw, fid, w_tb, kdepth, cfg.dst16, cfg.mmb, cfg.th, cfg.tw);
    const int64_t r = cfg.rem;
    if (!r) {
        return cyc;
    }
    const int64_t pcm = cfg.pcm, pcn = cfg.pcn;
    const double cyc_r = eff_pair_cycles(dtype, cfg.sh, r, fid, w_tb, kdepth, cfg.dst16, cfg.mmb, cfg.th, cfg.tw);
    return (double(pcn - r) * cyc + double(r) * cyc_r) / double(pcn) +
           rem_switch() * double(pcm / cfg.sh) / double(pcm * pcn * kdepth);
}

int64_t n_subblocks(const Cfg& c) { return int64_t(c.pcm / c.sh) * cdiv(c.pcn, c.sw); }

// ---- output writer tables (MEAS_dm s1, s10)
// W_TAB: the slowest core's cycles per output subblock of 1 / 2 / 4 tiles, one subblock in flight, by writer count
// W_CORES, DRAM / L1 output, all cores ("max") or the NoC0 / NoC1 halves ("n0" / "n1"). Measured lumped: MEAS_dm s1
// (dm_t2) and s10E (the 80-core point); register COMP. Used when the output is not priced on its routes (L1 output,
// nob > 1, no core geometry, or AMM_2D_OUT_LINKS=0); DESIGN §2.4 (Writer).
constexpr std::array<double, 6> W_CORES{1, 22, 44, 80, 88, 110};
using WRow = std::array<double, 6>;
struct WTab {
    WRow max, n0, n1;
};
const std::map<std::pair<std::string, int>, WTab>& w_tab() {
    static const std::map<std::pair<std::string, int>, WTab> t{
        {{"dram", 1},
         {{432, 446.5, 478.8, 873.2, 870.3, 1032.4}, {432, 443.8, 473.8, 634.6, 658.5, 745.9},
          {432, 444.2, 451.6, 477.9, 493.3, 552.1}}},
        {{"dram", 2},
         {{484, 539.8, 883.9, 1580.2, 1614.9, 1923.9}, {484, 529.0, 773.5, 1122.0, 1152.7, 1326.7},
          {484, 497.2, 535.2, 676.7, 788.6, 908.1}}},
        {{"dram", 4},
         {{586, 1025.9, 1753.9, 3172.6, 3198.0, 3819.9}, {586, 909.6, 1381.0, 2164.0, 2187.1, 2526.3},
          {586, 636.0, 818.8, 1163.7, 1329.6, 1563.0}}},
        {{"l1", 1},
         {{414, 422.7, 426.1, 434.2, 436.7, 448.7}, {414, 413.3, 416.0, 421.2, 422.7, 427.2},
          {414, 409.6, 411.6, 421.7, 424.2, 435.6}}},
        {{"l1", 2},
         {{480, 513.7, 524.0, 560.0, 576.8, 656.9}, {480, 502.8, 508.4, 522.0, 531.8, 547.0},
          {480, 484.5, 493.6, 530.5, 544.4, 599.6}}},
        {{"l1", 4},
         {{576, 767.9, 807.6, 1052.8, 1059.3, 1332.8}, {576, 703.8, 752.9, 792.5, 824.3, 875.7},
          {576, 601.0, 633.4, 859.4, 886.8, 984.8}}}};
    return t;
}

// P7: w_tab's rows by index (mem "dram" 0 / "l1" 1, subblock tiles 1 / 2 / 4, column "max" 0 / "n0" 1 / "n1" 2): the
// same rows without a string-keyed lookup per call
const WRow& w_row(const std::string& mem, int stv, const std::string& col) {
    static const auto rows = [] {
        std::array<std::array<std::array<const WRow*, 3>, 3>, 2> r{};
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 3; ++i) {
                const auto& t = w_tab().at({m == 0 ? "dram" : "l1", 1 << i});
                r[m][i] = {&t.max, &t.n0, &t.n1};
            }
        }
        return r;
    }();
    const int m = mem == "dram" ? 0 : (mem == "l1" ? 1 : -1);
    const int i = stv == 1 ? 0 : (stv == 2 ? 1 : (stv == 4 ? 2 : -1));
    if (m < 0 || i < 0) {
        return w_tab().at({mem, stv}).max;  // (throws, as the map lookup did)
    }
    return *rows[m][i][col == "max" ? 0 : (col == "n0" ? 1 : 2)];
}

// linear in the writer count between the measured points; beyond 110 writers a bandwidth-bound row (last point above
// 1.5 x the 1-writer point) grows with the writers: the 1.5 threshold is [A] (register COMP), PROVENANCE UNKNOWN
double w_interp(const WRow& ys, double x) {
    if (x >= W_CORES.back()) {
        return ys.back() > 1.5 * ys[0] ? ys.back() * std::max(1.0, x / W_CORES.back()) : ys.back();
    }
    for (size_t i = 0; i + 1 < W_CORES.size(); ++i) {
        if (x <= W_CORES[i + 1]) {
            return ys[i] + (ys[i + 1] - ys[i]) * (x - W_CORES[i]) / (W_CORES[i + 1] - W_CORES[i]);
        }
    }
    return ys.back();
}

// the largest aggregate (B/clk) the writer probe measured on column col (its writers: all cores for "max", half of them
// for "n0" / "n1"), over the subblock sizes 1 / 2 / 4 (_cost2d._w_cap)
double w_cap(const std::string& mem, const std::string& col) {
    const double n = col == "max" ? W_CORES.back() : W_CORES.back() / 2;
    double best = 0;
    bool first = true;
    for (int stv : {1, 2, 4}) {
        const WRow& ys = w_row(mem, stv, col);
        const double v = n * stv * 2048 / ys.back();
        if (first || v > best) {
            best = v;
            first = false;
        }
    }
    return best;
}

// unmeasured subblock sizes: 3 tiles the mean of 2 and 4, above 4 the 4-tile value x st / 4 [A] (register COMP);
// beyond the probe's writer count capped by the column's measured aggregate (w_cap; DESIGN §2.4 PF2 MAIN-2)
double writer_cycles(const std::string& mem, double st, const std::string& col, int64_t writers) {
    auto at = [&](int stv) {
        const double x = col == "max" ? double(writers) : double(2 * writers);
        return w_interp(w_row(mem, stv, col), std::max(1.0, x));
    };
    double y = 0;
    if (st == 1 || st == 2 || st == 4) {
        y = at(int(st));
    } else if (st == 3) {
        y = (at(2) + at(4)) / 2;
    } else {
        y = at(4) * st / 4;
    }
    const double x = col == "max" ? double(writers) : double(2 * writers);
    if (x > W_CORES.back()) {
        // PF2 (MAIN-2): more writers than the probe had share what that column's path delivered at the probe's size,
        // its largest aggregate over the subblock sizes (_w_cap: DRAM n1 288 B/clk)
        const double z = double(writers) * st * 2048 / w_cap(mem, col);
        y = z > y ? z : y;
    }
    return y;
}

// KRN (DESIGN.md 2.41): a DRAM output written posted (every automatmul program unless io.posted is false or debug hook
// OUT_POSTED=0); its writer closes with the fence (noc::fence_cyc) over the banks its pcm x pcn pages reach
bool posted_out(const Io& io, bool dout) { return dout && io.posted && out_posted(); }
double fence_cycles(int64_t pcm, int64_t pcn) { return noc::fence_cyc(int(std::min<int64_t>(8, pcm * pcn))); }

// program_2d's writers: row 0 and the sender column (nbx + nby - 1 cores) write on NoC0, the rest on NoC1 (AMM_2D_WR1,
// DESIGN §2.4 Writers); all1: every core on NoC1 (the transposed orientation)
double writer_subblock_cycles(const std::string& mem, double st, int64_t cores, int64_t nbx, int64_t nby, bool all1) {
    if (all1) {
        return writer_cycles(mem, st, "n1", cores);
    }
    const int64_t n0w = std::min(cores, nbx + nby - 1);
    double w = writer_cycles(mem, st, "n0", n0w);
    if (cores > n0w) {
        w = std::max(w, writer_cycles(mem, st, "n1", cores - n0w) * 1.0);
    }
    return w;
}

// A path-reserved linked multicast of nbytes in 16 KB packets (NOC_MAX_BURST_SIZE, NOC-18): the first packet's
// reservation over `hops` (MC_PR_CYC + MC_PR_HOP x hops), each further packet its flits + gap + an ack per destination;
// a short last packet saves its missing flits. Derived from _noc's mechanisms (DESIGN §2.18 N1 Multicast).
double mcast_us(double nbytes, int64_t dests, double hops, double f, double extra = 0.0) {
    if (dests <= 0) {
        return 0.0;
    }
    const int64_t npkt = std::max<int64_t>(1, int64_t(std::ceil(nbytes / 16384)));
    double cyc = C::MC_PR_CYC() + C::MC_PR_HOP * hops + double(npkt - 1) * (C::MC_PKT_CYC() + C::MC_PKT_DEST * double(dests) + extra);
    if (nbytes < double(npkt * 16384) && npkt > 1) {
        cyc -= (double(npkt * 16384) - nbytes) / C::LINK_B_CLK;
    }
    return cyc / (f * 1e3);
}

// the valid flag multicast after the data: a small packet + its reservation (NOC-29 + NOC-19; the east-end flag in
// situ is not cheaper, MEAS_dm s11)
double flag_us(double hops, double f) { return (C::PKT_CYC + C::MC_PR_HOP * hops) / (f * 1e3); }

// The untransposed in1 column multicast in its in-situ form (MC_COL): MC_COL_A + per 16 KB MC_COL_PKT + an ack per
// destination beyond the 7 of W5's measured column (dests - 7), bytes / 16 KB without rounding (register SW)
double mcast_col_us(double nbytes, int64_t dests, double f) {
    if (dests <= 0) {
        return 0.0;
    }
    return (C::MC_COL_A + nbytes / 16384 * (C::MC_COL_PKT + C::MC_PKT_DEST * double(dests - 7))) / (f * 1e3);
}

// column 0's NoC1 page cap by grid rows: C1_BCLK_8 at <= 8 rows, linear to C1_BCLK at 10 (MEAS_dm s5; 4 rows are
// per-reader limited, register COMP)
double c1_bclk(int64_t rows) {
    if (rows >= 10) {
        return C::C1_BCLK;
    }
    return C::C1_BCLK_8 + (C::C1_BCLK - C::C1_BCLK_8) * std::max(0.0, double(rows - 8)) / 2;
}

double r0_bclk(int64_t n) {
    return R0_BCLK[std::min<int64_t>(std::max<int64_t>(n, 1), int64_t(R0_BCLK.size())) - 1];
}

// the in0 readers' aggregate cap: untransposed, column 0's NoC1 path; transposed, row 0's NoC0 path (DESIGN §2.4 PF)
double in0_cap_bclk(int64_t n, bool tr) { return tr ? r0_bclk(n) : c1_bclk(n); }

// The CB slot rule (nslot): 3 slots when the sender runs a block ahead (amm in0 sender / read-ahead in1 sender) and
// nb >= 3, else double buffering (2, or 1 for a single K block). A program setting, not a measurement (DESIGN §2.4 CB
// depths); blk_pre / lb_cfg fall back to 2 in0 slots when 3 do not fit the CB budget.
uint32_t in1_slots(int64_t nb) { return nb >= 3 ? 3 : uint32_t(std::min<int64_t>(nb, 2)); }

// the prepared weight's strip layout: 32 strips, 4 per bank, column-interleaved over the 8 banks (copy of
// _hw.strip_widths; a layout choice, DESIGN §2.2)
std::vector<std::array<int64_t, 3>> strip_segments(int64_t Nt_full) {
    const int64_t q = Nt_full / 32, r = Nt_full % 32;
    std::array<int64_t, 8> extra;
    for (int b = 0; b < 8; ++b) {
        extra[b] = r / 8 + (b < r % 8 ? 1 : 0);
    }
    std::vector<std::array<int64_t, 3>> segs;
    int64_t c0 = 0;
    for (int j = 0; j < 4; ++j) {
        for (int b = 0; b < 8; ++b) {
            const int64_t w = q + (j < extra[b] ? 1 : 0);
            if (w) {
                segs.push_back({c0, w, b});
            }
            c0 += w;
        }
    }
    return segs;
}

// CMO-3 (DESIGN.md 2.32, _cost2d.segments_2d): the weight's strips as the 2D in1 readers see them: an in-place
// DRAM-interleaved / DRAM-sharded weight read with the output column permutation (Cfg::out_perm = Wb) has one strip of
// Wb columns per bank (bank b: permuted columns [b Wb, (b + 1) Wb)); prepared strips are strip_segments' 32
// (P7: memoised per thread on (Nt_full, perm); the same list)
const std::vector<std::array<int64_t, 3>>& segments_2d(int64_t Nt_full, uint32_t perm) {
    thread_local std::map<std::pair<int64_t, uint32_t>, std::vector<std::array<int64_t, 3>>> memo;
    auto [it, fresh] = memo.try_emplace({perm ? 0 : Nt_full, perm});
    if (fresh) {
        if (perm) {
            for (int64_t b = 0; b < 8; ++b) {
                it->second.push_back({b * int64_t(perm), int64_t(perm), b});
            }
        } else {
            it->second = strip_segments(Nt_full);
        }
    }
    return it->second;
}

// PF4 (N16-1): what a row-0 in1 sender's own next-block strip responses put on the NoC0 column links its block
// multicast runs: a response turning south at its bank's endpoint row r shares the links r -> nby - 1 when
// 1 <= r <= nby - 2. -> (bytes per block, bytes of one request per such bank summed) of the worst column
// NAT (il): a weight read tile by tile through its TensorAccessor: column c's tile of K row k is page k Nt_full + c in
// bank (k Nt_full + c) % 8, one request per tile. Over a K block the requests spread evenly over the 8 banks (exact when
// Nt_full % 8 == 0, balanced to one tile per row otherwise): segments of one tile, each bank carrying 1/8 of them
std::vector<std::array<int64_t, 3>> il_segments(int64_t Nt_full) {
    std::vector<std::array<int64_t, 3>> segs;
    for (int64_t c = 0; c < Nt_full; ++c) {
        segs.push_back({c, 1, c % 8});
    }
    return segs;
}

std::pair<int64_t, int64_t> resp_overlap(int64_t pcn, int64_t nbx, int64_t nby, int64_t nt0, int64_t Nt, int64_t Nt_full,
                                         int64_t ibw, int64_t w_tb, bool il = false, uint32_t perm = 0) {
    // each bank's NoC0 endpoint row in grid rows (EP_NOC0 y - 2). Spec: blackhole_140_arch (register PHYS)
    static constexpr std::array<int64_t, 8> EP_ROW{9, 0, 7, 3, 9, 1, 6, 4};
    const auto segs = il ? il_segments(Nt_full) : segments_2d(Nt_full, perm);  // (a copy: il_segments is a value)
    std::pair<int64_t, int64_t> worst{0, 0};
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        int64_t b = 0, r = 0;
        for (const auto& [c0, w, bank] : segs) {
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
            if (lo < hi && 1 <= EP_ROW[bank] && EP_ROW[bank] <= nby - 2) {
                b += (hi - lo) * ibw * w_tb;
                r += (hi - lo) * w_tb;
            }
        }
        worst = std::max(worst, std::make_pair(b, r));
    }
    return worst;
}

struct In1Shape {
    double link;
    int64_t nreq_max;
    double tot, occ;
};

// NAT-11 (il / trb): a weight read tile by tile, one request per tile; each bank's occupancy from the page map over
// one K block (all column senders read the same block at once): row-major [K, N] page k Nt + n, [N, K] page n Kt + k
// (a block of ibw < 8 rows sits in ibw banks when Kt % 8 == 0). Its own function: the 2D cycle model's strip shape
// (in1_shape) calls it for il weights only.
// NAT-4: the same read from an L1 weight: page p is served by L1 bank p % l1b (interleaved; a sharded weight's
// pages taken as spread over its l1b shard cores the same way), one target service (noc::T_SVC_L1) and the
// response's flits per request at the bank's core, at AICLK f; no DRAM channel
// (a sharded weight: the stored tensor's tile (r, c) in shard (r / shr) ceil(C / shc) + c / shc, one core each)
int64_t l1_bank(int64_t r, int64_t c, int64_t C, uint32_t l1b, uint32_t shr, uint32_t shc) {
    if (!shr || !shc) {
        return (r * C + c) % int64_t(l1b);
    }
    return ((r / shr) * cdiv(C, int64_t(shc)) + c / shc) % int64_t(l1b);
}

In1Shape in1_shape_l1(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                      bool trb, int64_t Kt, uint32_t l1b, double f, uint32_t shr = 0, uint32_t shc = 0) {
    std::vector<double> occ(l1b, 0.0);
    int64_t nreq_max = 0, tot = 0, link = 0;
    const double svc = (double(noc::T_SVC_L1) + double(noc::flits(double(w_tb)))) / (f * 1e3);
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        int64_t nreq = 0, b = 0;
        for (int64_t n = n0; n < n1; ++n) {
            for (int64_t k = 0; k < ibw; ++k) {
                occ[trb ? l1_bank(n, k, Kt, l1b, shr, shc) : l1_bank(k, n, Nt_full, l1b, shr, shc)] += svc;
                nreq += 1;
                b += w_tb;
            }
        }
        nreq_max = std::max(nreq_max, nreq);
        tot += b;
        link = std::max(link, b);
    }
    return {double(link), nreq_max, double(tot), *std::max_element(occ.begin(), occ.end())};
}

// FIT2 (DESIGN §2.48): a request's bank occupancy, ns: its bytes at the channel (CH0_GBPS, scaled by the request-size
// efficiency ratio eff) or the door's per-read floor (PRV-10, noc::door_read_floor, AICLK cycles taken at F_MAX: the
// GDDR-side ns a cycle count gives at the clock it was measured at), the larger; 0 extra from 576 B up
static double door_req_ns(double nbytes, double eff = 1.0) {
    return std::max(nbytes / (C::CH0_GBPS * eff), noc::door_read_floor(nbytes) / C::F_MAX);
}

In1Shape in1_shape_il(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                      bool trb, int64_t Kt) {
    std::array<double, 8> occ{};
    int64_t nreq_max = 0, tot = 0, link = 0;
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        int64_t nreq = 0, b = 0;
        for (int64_t n = n0; n < n1; ++n) {
            for (int64_t k = 0; k < ibw; ++k) {
                occ[(trb ? n * Kt + k : k * Nt_full + n) % 8] += door_req_ns(double(w_tb)) * 1e-3;
                nreq += 1;
                b += w_tb;
            }
        }
        nreq_max = std::max(nreq_max, nreq);
        tot += b;
        link = std::max(link, b);
    }
    return {double(link), nreq_max, double(tot), *std::max_element(occ.begin(), occ.end())};
}

// One K block of in1 strip reads, per column reader: link = the widest reader's bytes (its own column link), nreq_max
// its requests, tot = all readers' bytes, occ = the busiest bank's occupancy (ibw x door_req_ns per strip segment)
In1Shape in1_shape(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                   bool il = false, bool trb = false, int64_t Kt = 0, uint32_t l1b = 0, double f = 1.0,
                   uint32_t shr = 0, uint32_t shc = 0, uint32_t perm = 0) {
    if (il && l1b) {
        return in1_shape_l1(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, trb, Kt, l1b, f, shr, shc);
    }
    if (il) {
        return in1_shape_il(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, trb, Kt);
    }
    std::array<double, 8> occ{};
    const auto& segs = segments_2d(Nt_full, perm);  // CMO-3
    int64_t nreq_max = 0, tot = 0, link = 0;
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        int64_t nreq = 0, b = 0;
        for (const auto& [c0, w, bank] : segs) {
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
            if (lo < hi) {
                const int64_t sz = (hi - lo) * w_tb;
                occ[bank] += double(ibw) * door_req_ns(double(sz)) * 1e-3;
                nreq += ibw;
                b += ibw * sz;
            }
        }
        nreq_max = std::max(nreq_max, nreq);
        tot += b;
        link = std::max(link, b);
    }
    return {double(link), nreq_max, double(tot), *std::max_element(occ.begin(), occ.end())};
}

// CMO-3 round 4 (_cost2d._in1_door_us): the busiest DRAM door's time (us) for one K block of strip reads, every
// column reader's strip-row requests priced by the shared door model (noc::door_read_cycles, k = the column's busy doors)
// (per request max(bytes / (channel rate x door_hol_frac(k)), T_REQ_MIN, its flits); a door column = banks 0-3 / 4-7;
// summed per bank, x ibw K rows; the busiest door. Measured check: ff1 M 512 fp32 L1 in place 4.28 vs 4.38 us a block.
// DESIGN §2.32 CMO-3 round 4)
double in1_door_us(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                   double f, uint32_t perm) {
    std::array<std::vector<int64_t>, 8> reqs;
    const auto& segs = segments_2d(Nt_full, perm);
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        for (const auto& [c0, w, bank] : segs) {
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
            if (lo < hi) {
                reqs[bank].push_back((hi - lo) * w_tb);
            }
        }
    }
    double t = 0.0;
    for (int c = 0; c < 2; ++c) {
        int k = 0;
        for (int b = 4 * c; b < 4 * c + 4; ++b) {
            k += reqs[b].empty() ? 0 : 1;
        }
        for (int b = 4 * c; b < 4 * c + 4; ++b) {
            double s = 0.0;
            for (const int64_t sz : reqs[b]) {
                s += noc::door_read_cycles(double(sz), f, k);
            }
            t = std::max(t, double(ibw) * s);
        }
    }
    return t / (f * 1e3);
}

// The in1 block read time rd1 (us): the MAX of independent bottlenecks, each alone a floor on the block: the widest
// reader's column link (64 B / AICLK), its requests one after another (req_us each, IN1_CH_SHARE), all readers' bytes
// over the readers' aggregate cap (untransposed: the row-0 NoC0 cap r0_bclk, IN1_R0AGG; transposed: column 0's NoC1
// cap c1_bclk and each reader's share of it), and the busiest DRAM door. DESIGN §2.4 PF (IN1_R0AGG), §2.32 CMO-3.
double in1_block_us(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                    double f, double req_us, bool tr, bool il = false, bool trb = false, int64_t Kt = 0,
                    uint32_t l1b = 0, uint32_t shr = 0, uint32_t shc = 0, uint32_t perm = 0) {
    const auto s = in1_shape(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, il, trb, Kt, l1b, f, shr, shc, perm);
    double agg, per;
    if (!tr) {  // IN1_R0AGG
        agg = r0_bclk(nbx) * f;
        per = 0.0;
    } else {
        agg = c1_bclk(nbx) * f;
        per = s.link / (agg / double(nbx) * 1e3);
    }
    // CMO-3 round 4 (_cost2d.in1_block_us): the strip path's banks through the shared door model in place of the bank
    // occupancy (AMM_DEBUG=CMO=0 keeps the occupancy); il / L1 weights keep their own shapes
    const double occ = (cmo_enabled() && !il) ? in1_door_us(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, f, perm) : s.occ;
    return std::max({s.link / (C::LINK_B_CLK * f * 1e3), double(s.nreq_max) * req_us, agg ? s.tot / (agg * 1e3) : 0.0,
                     occ, per});
}

// PRV-2 (DESIGN §2.45): the strip read's response links. Debug hook 2D_RESP (_debug.py): "1" adds the busiest response
// link to the in1 block read; default off until its 10 release pick moves are measured (§2.45). Read once per
// debug::set generation, per thread.
bool resp_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_RESP", "") == "1";
        gen = g;
    }
    return on;
}
// PRVB2 (DESIGN §2.45): an L1-sharded output's writes on their routes. Debug hook 2D_OWL1 (_debug.py): "1" prices the
// output phase by out_l1_link_cycles (the busiest write link / ejection port from the first packed subblock, as a DRAM
// output's out_write_cycles) beside the writer table; default off until its pick moves are measured. Read once per
// debug::set generation, per thread.
bool owl1_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_OWL1", "") == "1";
        gen = g;
    }
    return on;
}
// R2D (DESIGN §2.49): debug hook 2D_RXLAW ("1": MC_RX_S / MC_COL_RX replaced by FIT2's receiver-port law, a
// multicast whose receivers also take another flow's packets lands at 1 + 0.5 f of its data time; default off until
// its pick moves are measured). Read once per debug::set generation, per thread.
// R2D2 (DESIGN §2.56, R2D-1): the tt in0 senders' shard reads of an L1-sharded input priced on their routes
// (in0_l1_link_cycles). R2D4 (DESIGN §2.63): default off again: its QB2 move (bs_rm_m1024 4/6/8 -> tr 3/8/8) measured
// 0.966 in place but 1.022 prepared (exabox 291599); debug hook 2D_I0RT ("1": on; A / B only). Read once per
// debug::set generation, per thread.
bool i0rt_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_I0RT", "") == "1";
        gen = g;
    }
    return on;
}
bool rxlaw_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_RXLAW", "") == "1";
        gen = g;
    }
    return on;
}
// W32 (DESIGN §2.46): the read-ahead in1 sender at any pcm. Debug hook 2D_RAPCM=0: only at pcm <= 2 (the earlier
// candidate set, A / B only). Read once per debug::set generation, per thread.
bool rapcm_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_RAPCM", "") != "0";
        gen = g;
    }
    return on;
}
// NAT23 (DESIGN.md 2.99.3): a DRAM weight read tile by tile (il: R2D's natural-order read, N % 8 != 0, [N, K]) has
// one request per tile, issued back to back by the in1 sender's stock TensorAccessor loop (mm2d_in1_sender_writer's
// interleaved path: tt-metal's in0 sender loop, noc::c_iss("in0_tt") 36 cycles a page) with many reads in flight;
// its request chain is that issue chain (In1Pre::iss_cyc: C_ISS1_BLK + requests x c_iss("in0_tt")), not
// C_REQ1_ALONE per request (the strip-row request's in-situ time, W8). Measured (Galaxy 298223, q27_o_p512 natw
// ibw 16, zones I1_RSV -> I1_BAR): 8.67-9.13 k cycles a block for 224 tile reads (37.9 a request past C_ISS1_BLK),
// the barrier after it 0.38-0.74 k (L1); the strip chain priced 12.6 k. Debug hook 2D_ILREQ=0: the strip chain
// (nreq x in1_req_us) and the strip issue (C_ISS1_REQ), as before (A / B only). Only the measured loop (In1Pre::il_iss):
// not an [N, K] weight's column walk (AMM_IN1_COLREAD) nor the fabric bit's transposed read (In1Pre::sp, AMM_RD1's
// <= 1 KiB pieces through amm_read_acc), each its own loop, not measured. Read once per debug::set generation, per
// thread.
bool ilreq_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_ILREQ", "") != "0";
        gen = g;
    }
    return on;
}
// W32B (DESIGN §2.46): the in1 strip readers' read concurrency (I1CONC). Debug hook 2D_I1CONC=0: every row-0 reader's
// block read priced at all nbx readers reading at once, as before (A / B only). Read once per debug::set generation,
// per thread.
bool i1conc_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_I1CONC", "") != "0";
        gen = g;
    }
    return on;
}
// W32B (DESIGN §2.46): the read-ahead in1 sender's block 0 overtaken by the other readers' early block 1 (RA0). Debug
// hook 2D_RA0=1 adds it to the read-ahead fill; default off: alone it moves the read-ahead prices away from the device
// (the stock sender's slowest reader lags each block by the same merge mechanism, unpriced; §2.46 W32B).
bool ra0_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_RA0", "") == "1";
        gen = g;
    }
    return on;
}
// W32 (DESIGN §2.46 BLK-2): debug hook 2D_SHN=1 adds subblocks taller than one row at pcn > 1 (grid_subs). Read once
// per debug::set generation, per thread.
bool shn_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_SHN", "") == "1";
        gen = g;
    }
    return on;
}
// PRV-3 (DESIGN §2.45): Q_RD per request path. Debug hook 2D_QPATH (_debug.py): "1" derives Q per request path instead
// of the lumped Q_RD 48; default off until its pick moves are measured (§2.45). Read once per debug::set generation,
// per thread.
bool qpath_enabled() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_QPATH", "") == "1";
        gen = g;
    }
    return on;
}

// PRV-2 / PRV-3 (DESIGN §2.45): the in1 strip read on the die's routes. Each in1 sender (untransposed: row 0, logical
// column x, reading on NoC0; transposed: column 0, logical row x, reading on NoC1: program_2d's n_in1s) reads its
// columns' segments, one request per K row and segment, from the segment bank's door on its NoC (noc::EP_NOC0 /
// EP_NOC1).
// - resp_fl: the busiest response link's flits per K block. A response leaves its door and follows the NoC's dimension
//   order (NoC0: +x then +y; NoC1: -y then -x) to the sender; a link moves one flit per cycle (noc::LINK_B), so a link
//   carrying the responses of several doors (the row-11 pair of NoC0, the x = 0 / x = 9 door columns of NoC1) passes
//   their flits one after another. Each response is noc::flits(bytes) (its data flits + the header). As ILCF2's
//   busiest-link bound (cost1d il_load): the max over links of the flits crossing it, no constant.
// - q_frac: the share of a block's requests a sender keeps in flight before its issue waits (IN1_PACED). Per request
//   path (sender -> door), the requests held below the sender: its NIU queue (il_req::NIU_Q = 20, ttsim's 16 + 4) and,
//   shared by the n senders reading that door, the door's accepted reads (noc::DOOR_RD 8) plus one request VC buffer
//   per backed-up hop of the request route (noc::REQ_VC_BUF 16 requests, a read request is one flit): Q = NIU_Q +
//   (DOOR_RD + REQ_VC_BUF h) / n (NTP 266622: 72 requests below row 7 = 8 door reads + 4 x 16). A sender's issue waits
//   on the first of its paths to fill: Q_s = min over its doors; q_frac = min over senders of min(1, Q_s / requests).
struct In1Paths {
    double resp_fl = 0.0;
    double q_frac = 1.0;
};
In1Paths in1_paths(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full, int64_t ibw, int64_t w_tb,
                   uint32_t perm, bool tr, const std::vector<int>& px) {
    In1Paths o;
    const int nc = tr ? 1 : int(nbx);
    if (int(px.size()) < nc || (tr && nbx > 10)) {
        return o;
    }
    const int noc = tr ? 1 : 0;
    const auto& segs = segments_2d(Nt_full, perm);
    std::vector<double> lk(size_t(noc::GX * noc::GY * 2), 0.0);
    std::array<int64_t, 8> nrd{};  // senders reading each door
    struct Rq {
        int x, b;
        int64_t n;
    };
    std::vector<Rq> rq;
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
        const noc::XY s = tr ? noc::XY{px[0], int(x) + 2} : noc::XY{px[size_t(x)], 2};
        std::array<bool, 8> rd{};
        for (const auto& [c0, w, bank] : segs) {
            const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
            if (lo >= hi) {
                continue;
            }
            const double fl = double(noc::flits(double((hi - lo) * w_tb))) * double(ibw);
            const noc::XY d = tr ? noc::EP_NOC1[size_t(bank)] : noc::EP_NOC0[size_t(bank)];
            int X = d.first, Y = d.second;
            if (!tr) {  // NoC0: +x along the door's row, then +y down the sender's column
                for (; X != s.first; X = (X + 1) % noc::GX) {
                    lk[size_t((Y * noc::GX + X) * 2)] += fl;
                }
                for (; Y != s.second; Y = (Y + 1) % noc::GY) {
                    lk[size_t((Y * noc::GX + X) * 2 + 1)] += fl;
                }
            } else {  // NoC1: -y up the door's column, then -x along the sender's row
                for (; Y != s.second; Y = (Y - 1 + noc::GY) % noc::GY) {
                    lk[size_t((Y * noc::GX + X) * 2 + 1)] += fl;
                }
                for (; X != s.first; X = (X - 1 + noc::GX) % noc::GX) {
                    lk[size_t((Y * noc::GX + X) * 2)] += fl;
                }
            }
            rd[size_t(bank)] = true;
            rq.push_back({int(x), int(bank), ibw});
        }
        for (int b = 0; b < 8; ++b) {
            nrd[size_t(b)] += rd[size_t(b)] ? 1 : 0;
        }
    }
    o.resp_fl = *std::max_element(lk.begin(), lk.end());
    std::vector<double> qs(size_t(nbx), INF);
    std::vector<int64_t> nq(size_t(nbx), 0);
    for (const auto& r : rq) {
        const noc::XY s = tr ? noc::XY{px[0], r.x + 2} : noc::XY{px[size_t(r.x)], 2};
        const noc::XY d = tr ? noc::EP_NOC1[size_t(r.b)] : noc::EP_NOC0[size_t(r.b)];
        const double h = double(noc::hops(noc, s, d));
        const double q = double(il_req::NIU_Q) +
                         (double(noc::DOOR_RD) + double(noc::REQ_VC_BUF) * h) / double(std::max<int64_t>(1, nrd[size_t(r.b)]));
        qs[size_t(r.x)] = std::min(qs[size_t(r.x)], q);
        nq[size_t(r.x)] += r.n;
    }
    for (int64_t x = 0; x < nbx; ++x) {
        if (nq[size_t(x)] > 0) {
            o.q_frac = std::min(o.q_frac, std::min(1.0, qs[size_t(x)] / double(nq[size_t(x)])));
        }
    }
    return o;
}

// PSF step 2: in1_block_us split into its f-independent part (the strip shape, the doors' requests), prepared once per
// configuration, and its evaluation at an AICLK (the same operations in the same order: the same value)
struct In1Pre {
    bool generic = false;  // an L1 weight read tile by tile: its shape depends on f (in1_block_us itself)
    int64_t pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, Kt;
    bool il, trb;
    uint32_t l1b, shr, shc, perm;
    In1Shape s{};
    bool door = false;
    std::array<std::vector<int64_t>, 8> reqs;
    std::array<std::vector<double>, 8> req_fl;  // P7: door_read_cycles' flit floor of each request (f-independent)
    In1Paths paths{};  // PRV-2 / PRV-3: the response links and request paths (set with a die geometry)
    bool has_paths = false;
    double ra0 = 0.0;  // W32B RA0: the read-ahead block 0's overtaken share, in blocks of its door column (see ra0_frac)
    // FAB (DESIGN.md 2.41 item 4): the transposed program under the fabric bit reads its weight on NoC1 in <= 1 KiB
    // commands (mm2d_in1_sender_writer.cpp AMM_RD1). Per reader (column-0 sender) its requests and the pieces beyond
    // one per request (each a plain command: RD1_WS_PLAIN cycles of issue and a header flit); each door request is its
    // pieces, each at the channel's efficiency for its size relative to the whole request's (req_eff)
    bool sp = false;
    std::vector<std::pair<double, double>> rx;  // per reader: (requests, extra pieces) per K block
    std::array<std::vector<double>, 8> req_ef;  // per door request: its channel efficiency factor (1: unsplit)
    double occ_sp = 0.0;                        // il: the busiest bank's occupancy with the pieces
    In1Pre(int64_t pcn_, int64_t nbx_, int64_t nt0_, int64_t Nt_, int64_t Nt_full_, int64_t ibw_, int64_t w_tb_,
           bool il_, bool trb_, int64_t Kt_, uint32_t l1b_, uint32_t shr_, uint32_t shc_, uint32_t perm_,
           bool tr_ = false, const std::vector<int>* px_ = nullptr)
        : pcn(pcn_), nbx(nbx_), nt0(nt0_), Nt(Nt_), Nt_full(Nt_full_), ibw(ibw_), w_tb(w_tb_), Kt(Kt_), il(il_), trb(trb_),
          l1b(l1b_), shr(shr_), shc(shc_), perm(perm_) {
        generic = il && l1b;
        if (generic) {
            return;
        }
        s = in1_shape(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, il, trb, Kt, l1b, 1.0, shr, shc, perm);
        door = cmo_enabled() && !il;
        sp = tr_ && fabric_bit();  // FAB: the transposed weight read on NoC1 under the fabric bit
        if (sp) {
            // per reader: its requests per K block and the extra pieces (strips: one request per K row and segment;
            // il: one per tile); the link bytes gain a header flit per extra piece
            double link_sp = 0.0;
            std::array<double, 8> occ{};
            const auto& segs = segments_2d(Nt_full, perm);
            for (int64_t x = 0; x < nbx; ++x) {
                const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
                double nreq = 0.0, extra = 0.0, b = 0.0;
                if (il) {
                    const double p = double(rd1_pieces(double(w_tb)));
                    for (int64_t n = n0; n < n1; ++n) {
                        for (int64_t k = 0; k < ibw; ++k) {
                            double o = 0.0;
                            for (double left = double(w_tb); left > 0.0; left -= RD1_MAX) {
                                const double pc = std::min<double>(left, RD1_MAX);
                                o += door_req_ns(pc, req_eff(pc) / req_eff(double(w_tb)));
                            }
                            occ[(trb ? n * Kt + k : k * Nt_full + n) % 8] += o * 1e-3;
                        }
                    }
                    nreq = double((n1 - n0) * ibw);
                    extra = nreq * (p - 1.0);
                    b = double((n1 - n0) * ibw * w_tb);
                } else {
                    for (const auto& [c0, w, bank] : segs) {
                        const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
                        if (lo < hi) {
                            const double sz = double((hi - lo) * w_tb);
                            nreq += double(ibw);
                            extra += double(ibw) * (double(rd1_pieces(sz)) - 1.0);
                            b += double(ibw) * sz;
                        }
                    }
                }
                rx.emplace_back(nreq, extra);
                link_sp = std::max(link_sp, b + extra * noc::FLIT);
            }
            s.link = link_sp;
            if (il) {
                occ_sp = *std::max_element(occ.begin(), occ.end());
            }
        }
        if (door) {  // (in1_door_us' request lists)
            const auto& segs = segments_2d(Nt_full, perm);
            for (int64_t x = 0; x < nbx; ++x) {
                const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
                for (const auto& [c0, w, bank] : segs) {
                    const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
                    if (lo < hi) {
                        const int64_t sz = (hi - lo) * w_tb;
                        if (sp && sz > int64_t(RD1_MAX)) {  // FAB: the request's <= 1 KiB pieces
                            for (int64_t left = sz; left > 0; left -= int64_t(RD1_MAX)) {
                                const int64_t pc = std::min<int64_t>(left, int64_t(RD1_MAX));
                                reqs[bank].push_back(pc);
                                req_fl[bank].push_back(double(noc::flits(double(pc))) * noc::FLIT / noc::LINK_B);
                                req_ef[bank].push_back(req_eff(double(pc)) / req_eff(double(sz)));
                            }
                            continue;
                        }
                        reqs[bank].push_back(sz);
                        req_fl[bank].push_back(double(noc::flits(double(sz))) * noc::FLIT / noc::LINK_B);
                        req_ef[bank].push_back(1.0);
                    }
                }
            }
            if (px_) {  // PRV-2 / PRV-3 (DESIGN §2.45)
                paths = in1_paths(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, perm, tr_, *px_);
                has_paths = true;
                if (!tr_) {
                    ra0 = ra0_frac(*px_);
                }
            }
        }
    }
    // W32B RA0 (DESIGN §2.46): the read-ahead sender issues block 1's strips right after block 0's (both slots free at
    // the start), so every reader's block 1 is queued with the block 0s. The row-0 readers' NoC0 requests run +x along
    // row 0 (physical y 2) to a door column (banks 0-3 at x 0, 4-7 at x 9: noc::EP_NOC0), then +y to the door. A door
    // column holds its requests first in first out up to C = its 4 doors' accepted reads (4 DOOR_RD) + REQ_VC_BUF per
    // hop from row 0 down to the door row (the smallest over its doors: BLK-1b's il_fifo_cap form, §2.46); further up,
    // each row-0 router's round robin serves its own reader as much as all the readers before it (the merges), so a
    // reader's block 0 is overtaken by the block 1 of the readers between it and the column (downstream), less what
    // fits in C. Per reader S and column: (D - C x the downstream requests' mean bytes) / W, D = the downstream readers'
    // block bytes to that column, W = every reader's block bytes to it; the largest (0 when no reader is overtaken).
    // The column serves that extra at the rate it served the block 0s: rd1 x this fraction (blk_at).
    double ra0_frac(const std::vector<int>& px) const {
        if (int(px.size()) < nbx || nbx < 2) {
            return 0.0;
        }
        const auto& segs = segments_2d(Nt_full, perm);
        std::vector<std::array<double, 2>> wb(size_t(nbx), {0.0, 0.0}), wr(size_t(nbx), {0.0, 0.0});
        std::array<double, 2> W{0.0, 0.0};
        for (int64_t x = 0; x < nbx; ++x) {
            const int64_t n0 = nt0 + x * pcn, n1 = nt0 + std::min(Nt, (x + 1) * pcn);
            for (const auto& [c0, w, bank] : segs) {
                const int64_t lo = std::max(n0, c0), hi = std::min(n1, c0 + w);
                if (lo < hi) {
                    const size_t col = size_t(bank / 4);
                    wb[size_t(x)][col] += double((hi - lo) * w_tb * ibw);
                    wr[size_t(x)][col] += double(ibw);
                    W[col] += double((hi - lo) * w_tb * ibw);
                }
            }
        }
        double best = 0.0;
        for (size_t col = 0; col < 2; ++col) {
            if (W[col] <= 0.0) {
                continue;
            }
            const int X = noc::EP_NOC0[4 * col].first;
            int hmin = noc::GY;
            for (size_t b = 4 * col; b < 4 * col + 4; ++b) {
                hmin = std::min(hmin, ((noc::EP_NOC0[b].second - 2) % noc::GY + noc::GY) % noc::GY);
            }
            const double C = double(4 * noc::DOOR_RD + noc::REQ_VC_BUF * hmin);
            for (int64_t s = 0; s < nbx; ++s) {
                if (wb[size_t(s)][col] <= 0.0) {
                    continue;
                }
                double D = 0.0, R = 0.0;
                for (int k = (px[size_t(s)] + 1) % noc::GX; k != X; k = (k + 1) % noc::GX) {
                    for (int64_t y = 0; y < nbx; ++y) {
                        if (px[size_t(y)] == k) {
                            D += wb[size_t(y)][col];
                            R += wr[size_t(y)][col];
                        }
                    }
                }
                if (R > 0.0) {
                    best = std::max(best, (D - C * D / R) / W[col]);
                }
            }
        }
        return best;
    }
    // resp: add the busiest response link (PRV-2; the estimate's blk_at; the grid bounds take the read without it, a
    // smaller value, so they stay bounds)
    double eval(double f, double req_us, bool tr, bool resp = false) const {
        if (generic) {
            return in1_block_us(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, f, req_us, tr, il, trb, Kt, l1b, shr, shc, perm);
        }
        double agg, per;
        if (!tr) {  // IN1_R0AGG
            agg = r0_bclk(nbx) * f;
            per = 0.0;
        } else {
            agg = c1_bclk(nbx) * f;
            per = s.link / (agg / double(nbx) * 1e3);
        }
        double occ = door ? door_occ(f) : s.occ;
        const double rl = (resp && has_paths && resp_enabled()) ? paths.resp_fl / (f * 1e3) : 0.0;  // PRV-2
        if (sp && il) {
            occ = occ_sp;
        }
        return std::max({s.link / (C::LINK_B_CLK * f * 1e3), chain_us(f, req_us), agg ? s.tot / (agg * 1e3) : 0.0,
                         occ, per, rl});
    }
    // the busiest door's time for one K block of every reader's requests (us at f; in1_door_us' door model)
    double door_occ(double f) const {
        double t = 0.0;
        for (int c = 0; c < 2; ++c) {
            int k = 0;
            for (int b = 4 * c; b < 4 * c + 4; ++b) {
                k += reqs[b].empty() ? 0 : 1;
            }
            // P7: noc::door_read_cycles(sz, f, k) term by term, its rate and flit floor hoisted (the same values)
            const double den = noc::ch_bclk(f) * noc::door_hol_frac(k);
            for (int b = 4 * c; b < 4 * c + 4; ++b) {
                double sm = 0.0;
                const auto& rq = reqs[b];
                const auto& fl = req_fl[b];
                const auto& ef = req_ef[b];  // (FAB: 1 unless split)
                for (size_t i = 0; i < rq.size(); ++i) {
                    sm += std::max({double(rq[i]) / (den * ef[i]), noc::T_REQ_MIN, fl[i]});
                }
                t = std::max(t, double(ibw) * sm);
            }
        }
        return t / (f * 1e3);
    }
    // the widest reader's requests one after another (req_us each); FAB: each extra piece its plain issue
    // (RD1_WS_PLAIN) and the channel residual req_us carries beyond C_REQ1_ALONE
    // NAT23: the measured loop only: the natural-order TensorAccessor tile read (not an [N, K] weight's column walk,
    // AMM_IN1_COLREAD, nor FAB's AMM_RD1 pieces: both unmeasured)
    bool il_iss() const { return il && !trb && !sp && ilreq_enabled(); }
    double chain_us(double f, double req_us) const {
        if (il_iss()) {  // NAT23: the tile reads' issue chain
            return iss_cyc() / (f * 1e3);
        }
        if (!sp) {
            return double(s.nreq_max) * req_us;
        }
        const double xp = std::max(0.0, req_us - C::C_REQ1_ALONE / (f * 1e3)) + rd1_ws() / (f * 1e3);
        double t = 0.0;
        for (const auto& [nr, ex] : rx) {
            t = std::max(t, nr * req_us + ex * xp);
        }
        return t;
    }
    // the in1 sender RISC's issue per block (C_ISS1_BLK + C_ISS1_REQ per request; FAB: RD1_WS_PLAIN per extra piece)
    double iss_cyc() const {
        // NAT23: an il reader's request is the stock TensorAccessor tile read (noc::c_iss("in0_tt"))
        const double rq = il_iss() ? noc::c_iss("in0_tt") : C::C_ISS1_REQ;
        if (!sp) {
            return C::C_ISS1_BLK + double(s.nreq_max) * rq;
        }
        double t = 0.0;
        for (const auto& [nr, ex] : rx) {
            t = std::max(t, C::C_ISS1_BLK + nr * rq + ex * rd1_ws());
        }
        return t;
    }
    // W32B I1CONC (untransposed strips only): eval's terms split by whether they are shared by the readers reading at
    // the same time (the row-0 aggregate's bytes, the busiest door's and response link's work of one block of every
    // reader) or the reader's own (its column link, its requests one after another). own: max of the own terms; tot:
    // every reader's bytes (B); occ / rl: the busiest door's / response link's time for all readers' block (us).
    struct Parts {
        double own, tot, occ, rl;
    };
    Parts parts(double f, double req_us, bool resp) const {
        double occ = door ? door_occ(f) : s.occ;
        const double rl = (resp && has_paths && resp_enabled()) ? paths.resp_fl / (f * 1e3) : 0.0;
        if (sp && il) {
            occ = occ_sp;
        }
        return {std::max(s.link / (C::LINK_B_CLK * f * 1e3), chain_us(f, req_us)), s.tot, occ, rl};
    }
};

// W32B I1CONC (DESIGN §2.46): the row-0 in1 strip readers' block read when c of the nbx readers read at the same time.
// rd1's shared terms are one block of every reader at once (all nbx); with c reading, a reader's read shares the row-0
// aggregate with the c - 1 others only (R0_BCLK at c readers, linear between its entries: the same _noc.Sim table) and
// the busiest door / response link carries c / nbx of their block's work while it reads; its own terms (column link,
// requests) are unchanged. At c = nbx: rd1 itself (full). Each reader reads a share rho = rd / lam of a period lam (its
// read duty), so on average c = 1 + (nbx - 1) rho read at once: IN0_CONC's form for the in0 rows (DESIGN §2.4 W7).
double r0_bclk_c(double c) {
    const double cc = std::min(std::max(c, 1.0), double(R0_BCLK.size()));
    const size_t i = std::min(size_t(cc) - 1, R0_BCLK.size() - 2);
    return R0_BCLK[i] + (R0_BCLK[i + 1] - R0_BCLK[i]) * (cc - double(i + 1));
}
struct R1Conc {
    bool on = false;  // untransposed strips with more than one reader (else every value is full)
    double own = 0, tot = 0, occ = 0, rl = 0, fk = 1, n = 1, full = 0;  // (In1Pre::Parts at f; tot in B, else us)
    // rd1 (In1Pre::eval's value: full) and its parts from one pass over the doors (untransposed, not generic: eval's
    // terms are exactly own, the aggregate, occ and rl)
    static R1Conc of(const In1Pre& q, double f, double req_us, bool tr, bool resp) {
        R1Conc r;
        if (q.generic || tr) {
            r.full = q.eval(f, req_us, tr, resp);
            return r;
        }
        const In1Pre::Parts pt = q.parts(f, req_us, resp);
        r.full = std::max({pt.own, pt.tot / (r0_bclk(q.nbx) * f * 1e3), pt.occ, pt.rl});
        if (!q.il && q.nbx > 1 && i1conc_enabled()) {
            r.on = true;
            r.own = pt.own;
            r.tot = pt.tot;
            r.occ = pt.occ;
            r.rl = pt.rl;
            r.fk = f * 1e3;
            r.n = double(q.nbx);
        }
        return r;
    }
    // the block read with c readers reading at once
    double at_c(double c) const {
        if (!on || c >= n) {
            return full;
        }
        const double sh = c / n;
        return std::max({own, tot * sh / (r0_bclk_c(c) * fk), occ * sh, rl * sh});
    }
    // The read at a period: the largest fixed point of rho = F(rho), F increasing (rd(c) rises with c = 1 + (nbx - 1)
    // rho), which the falling iteration from rho = 1 reaches. It is sup{rho : F(rho) >= rho}; F is the max of the terms,
    // so it is the largest of each term's sup, each in closed form in c: own (a constant), occ / rl (c / nbx of their
    // work: linear), the aggregate (tot c / (nbx R0(c)), R0 linear on each segment between its entries: a quadratic per
    // segment, segments scanned from the top). Two forms of the duty: at a given period lam, rho = rd / lam (cm = 0); in
    // the stock chain's own period lam = D + rd, rho = rd / (D + rd) (cm = 1, D = L + mc).
    double sup_c(bool cm, double M) const {
        const double K = tot / (n * fk);  // the aggregate term at c: K c / R0(c)
        const double ow = own, oc = std::max(occ, rl) / n;  // occ / rl at c: oc c
        double best = 1.0;
        // own: rho <= own / M (lam form) or own / (own + D) (chain form)
        best = std::max(best, 1.0 + (n - 1.0) * (cm ? ow / (ow + M) : ow / M));
        // occ / rl: lam form oc c (n - 1) >= M (c - 1); chain form oc c (n - c) >= M (c - 1)
        if (oc > 0.0) {
            if (!cm) {
                const double d = M - oc * (n - 1.0);
                best = std::max(best, d > 0.0 ? M / d : n);
            } else {  // -oc c^2 + (oc n - M) c + M >= 0: its larger root
                const double b = oc * n - M;
                best = std::max(best, (b + std::sqrt(b * b + 4.0 * oc * M)) / (2.0 * oc));
            }
        }
        // the aggregate: P(c) = K c g(c) - M (c - 1) R0(c) >= 0, g = n - 1 (lam form) or n - c (chain form)
        if (K > 0.0 && best < n) {
            const int top = int(std::min<double>(std::ceil(n), double(R0_BCLK.size())));
            for (int i = top - 1; i >= 1; --i) {  // segment [i, i + 1] of c (R0_BCLK[i - 1] .. R0_BCLK[i])
                const double lo = double(i), hi = std::min(double(i + 1), n);
                if (hi <= best) {
                    break;
                }
                const double B = R0_BCLK[size_t(i)] - R0_BCLK[size_t(i - 1)], A = R0_BCLK[size_t(i - 1)] - B * lo;
                // R0(c) = A + B c on the segment; (c - 1)(A + B c) = B c^2 + (A - B) c - A
                const double a2 = (cm ? -K : 0.0) - M * B;
                const double a1 = K * (cm ? n : n - 1.0) - M * (A - B);
                const double a0 = M * A;
                auto P = [&](double c) { return (a2 * c + a1) * c + a0; };
                if (P(hi) >= 0.0) {
                    best = std::max(best, hi);
                    break;
                }
                // the largest root in [lo, hi] with P >= 0 below it
                double r[2];
                int nr = 0;
                if (std::abs(a2) < 1e-300) {
                    if (a1 != 0.0) {
                        r[nr++] = -a0 / a1;
                    }
                } else {
                    const double disc = a1 * a1 - 4.0 * a2 * a0;
                    if (disc >= 0.0) {
                        const double sq = std::sqrt(disc);
                        r[nr++] = (-a1 + sq) / (2.0 * a2);
                        r[nr++] = (-a1 - sq) / (2.0 * a2);
                    }
                }
                double found = -1.0;
                for (int k = 0; k < nr; ++k) {
                    if (r[k] >= lo && r[k] <= hi && r[k] > found && P(std::max(lo, r[k] - 1e-9)) >= 0.0) {
                        found = r[k];
                    }
                }
                if (found >= 0.0) {
                    best = std::max(best, found);
                    break;
                }
            }
        }
        return std::min(best, n);
    }
    // the block read at a loop period lam (rho = rd / lam); non-increasing in lam
    double at_lam(double lam) const {
        if (!on || !(lam > 0.0) || full >= lam) {
            return full;
        }
        return at_c(sup_c(false, lam));
    }
    // the stock chain's own period: the root of lam = max(iss, L + rd(lam)) + mc (mc: at most its multicast window)
    double chain_root(double iss, double L, double mc) const {
        if (!on) {
            return std::max(iss, L + full) + mc;
        }
        const double r = at_c(sup_c(true, L + mc));
        if (L + r >= iss) {
            return L + r + mc;
        }
        return iss + mc;  // (the issue binds: the period iss + mc, its read below it)
    }
};

// P6: In1Pre per thread on its arguments and the CMO hook (a configuration's bound re-derived it on every call; the
// strip shape and the door requests depend on neither the clock nor the K block's sender): the same object, so the
// same values. P7: held by shared_ptr (a grid's bound terms keep theirs across a memo reset)
std::shared_ptr<const In1Pre> in1_pre_shared(int64_t pcn, int64_t nbx, int64_t nt0, int64_t Nt, int64_t Nt_full,
                                             int64_t ibw, int64_t w_tb, bool il, bool trb, int64_t Kt, uint32_t l1b,
                                             uint32_t shr, uint32_t shc, uint32_t perm, bool tr = false,
                                             const std::vector<int>* px = nullptr) {
    using Key = std::array<int64_t, 15>;
    struct H {
        size_t operator()(const Key& k) const {
            uint64_t h = 1469598103934665603ull;
            for (int64_t v : k) {
                h = (h ^ uint64_t(v)) * 1099511628211ull;
            }
            return size_t(h ^ (h >> 29));
        }
    };
    thread_local std::unordered_map<Key, std::shared_ptr<const In1Pre>, H> memo;
    Key k{pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb,
          int64_t(il) | (int64_t(trb) << 1) | (int64_t(cmo_enabled()) << 2) | (int64_t(tr && fabric_bit()) << 3),
          Kt, l1b, shr, shc, perm, 0, 0};  // (FAB: the transposed split read under the fabric bit)
    if (px) {  // PRV-2 / PRV-3: the die's columns (each < 32: 5 bits; 12 in slot 13, the rest and tr in slot 14)
        int64_t a0 = 0, a1 = 1;
        for (size_t i = 0; i < px->size(); ++i) {
            (i < 12 ? a0 : a1) = ((i < 12 ? a0 : a1) << 5) | int64_t((*px)[i] & 31);
        }
        k[13] = a0;
        k[14] = (a1 << 2) | 2 | int64_t(tr);
    }
    auto& e = memo[k];
    if (!e) {
        auto p = std::make_shared<const In1Pre>(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, il, trb, Kt, l1b, shr, shc, perm,
                                                tr, px);
        if (memo.size() > 65536) {
            memo.clear();
            memo.emplace(k, p);
            return p;
        }
        e = p;
    }
    return e;
}

// IN1_CH_SHARE (W11): one in1 strip-row request = C_REQ1_ALONE + the mean residual service of an in0 page queued at the
// channel: u0 (the in0 stream's share of 8 channels at CH_PG_GBPS) x one page's service / 2. Predicted 65.6 vs 61.7 /
// 58.6 measured (DESIGN §2.4 Cost model; also the 1D weight request, §2.18 N2).
double in1_req_us(double f, double in0_gbps, double atb) {  // IN1_CH_SHARE
    const double u0 = std::min(1.0, in0_gbps / (8 * C::CH_PG_GBPS));
    return C::C_REQ1_ALONE / (f * 1e3) + u0 * atb / (C::CH_PG_GBPS * 1e3) / 2;  // half an activation page queued
}

namespace {
double in0_bank_balance_calc(int64_t Mt, int64_t Kt, int64_t ibw, int64_t nb);
}  // namespace
// The in0 pages' bank balance: per K block (the first min(nb, 8)), mean bank load / busiest bank load of the pages
// r Kt + k over the 8 banks; averaged. Scales the in0 aggregate (8 x CH_PG_GBPS x balance). Derived: the interleaved
// page map, no constant.
// PSF: memoised per thread (a function of four integers)
double in0_bank_balance(int64_t Mt, int64_t Kt, int64_t ibw, int64_t nb) {
    struct H {
        size_t operator()(const std::array<int64_t, 4>& k) const noexcept {
            uint64_t x = uint64_t(k[0]) * 0x9E3779B97F4A7C15ull ^ uint64_t(k[1]) * 0xC2B2AE3D27D4EB4Full ^
                         uint64_t(k[2]) * 0x165667B19E3779F9ull ^ uint64_t(k[3]) * 0x27D4EB2F165667C5ull;
            x ^= x >> 31;
            x *= 0xBF58476D1CE4E5B9ull;
            return size_t(x ^ (x >> 29));
        }
    };
    thread_local std::unordered_map<std::array<int64_t, 4>, double, H> memo;
    const std::array<int64_t, 4> key{Mt, Kt, ibw, nb};
    if (auto it = memo.find(key); it != memo.end()) {
        return it->second;
    }
    return memo.emplace(key, in0_bank_balance_calc(Mt, Kt, ibw, nb)).first->second;
}
namespace {
double in0_bank_balance_calc(int64_t Mt, int64_t Kt, int64_t ibw, int64_t nb) {
    std::vector<double> bal;
    // P7: page r Kt + k counted by residue classes ((r mod 8) (Kt mod 8) + k mod 8, mod 8): the same integer loads
    auto res_count = [](int64_t a, int64_t b) {
        std::array<int64_t, 8> c{};
        const int64_t n = b > a ? b - a : 0;
        for (int64_t j = 0; j < 8; ++j) {
            c[size_t((a + j) % 8)] = n / 8 + (j < n % 8 ? 1 : 0);
        }
        return c;
    };
    std::array<int64_t, 8> rb{};  // rows by r Kt mod 8
    {
        const auto rc = res_count(0, Mt);
        for (int64_t j = 0; j < 8; ++j) {
            rb[size_t((j * (Kt % 8)) % 8)] += rc[size_t(j)];
        }
    }
    for (int64_t blk = 0; blk < std::min<int64_t>(nb, 8); ++blk) {
        std::array<int64_t, 8> load{};
        const auto kc = res_count(blk * ibw, (blk + 1) * ibw);
        for (int a = 0; a < 8; ++a) {
            if (rb[size_t(a)]) {
                for (int b = 0; b < 8; ++b) {
                    load[size_t((a + b) % 8)] += rb[size_t(a)] * kc[size_t(b)];
                }
            }
        }
        const int64_t s = std::accumulate(load.begin(), load.end(), int64_t(0));
        bal.push_back(double(s) / 8 / double(*std::max_element(load.begin(), load.end())));
    }
    double t = 0;
    for (double v : bal) {
        t += v;
    }
    return t / double(bal.size());
}
}  // namespace

std::string tb_name(uint32_t w_tb) { return w_tb >= 2048 ? "bf16" : (w_tb == 576 ? "bf4" : "bf8"); }  // (NAT-4: fp32 as bf16)

// L1 bytes per output tile: the output CB tile + a 4 KB fp32 partials tile (OUT_IN_PARTIALS off)
// OUT_IN_PARTIALS off; NAT8: the partials CB's tile is the output's (tt-metal's interm0 tile: 32 x tw, fp32); NAT7: th rows
double out_l1(uint32_t ocb, uint32_t th = 32, uint32_t tw = 32) { return double(ocb + 4 * th * tw); }

}  // namespace internal

using namespace internal;

namespace {
// NAT: an in0 sender's page rate from an L1-sharded input (Io in_mh / in_kw): the senders whose pcm rows share one
// shard (ceil(in_mh / pcm), at most nby) read the same K block from its core at the same time, so their responses
// share that core's NoC port at LINK_B_CLK bytes per cycle; a K block spanning ceil(ibw / in_kw) shard columns spreads
// over that many cores. r0: the interleaved-L1 rate (GB/s); returns it capped.
// (Known miss: ws_p512 -11 to -15 %, this port rate is too fast; DESIGN §2.37, §2.24.)
double in0_shard_cap(double r0, const Io& io, int64_t pcm, int64_t ibw, int64_t nby, double f) {
    if (!io.in_mh || io.din) {
        return r0;
    }
    const int64_t share = std::clamp<int64_t>(cdiv(int64_t(io.in_mh), pcm), 1, std::max<int64_t>(1, nby));
    const int64_t spans = std::max<int64_t>(1, io.in_kw ? cdiv(ibw, int64_t(io.in_kw)) : 1);
    return std::min(r0, C::LINK_B_CLK * f * double(std::min(spans, share)) / double(share));
}
}  // namespace

// NAT: one subblock's bias pass in mm2d_compute (fp32 pack to the scratch CB, the bcast add's unpack of both tiles and
// its math, the configuration switches to the add and back to the matmul), from the BANDS copy-out constants: per tile
// an accumulating pack (43.3), a copy pass (59) and one more unpack (16), per pass 370 [A: BANDS-measured, the 2D
// kernel's pass not measured; DESIGN §2.24 NAT]
double bias_sub_cycles(double tiles) { return tiles * (43.3 + 59.0 + 16.0) + 370.0; }
// GCL5 (C9, DESIGN.md 2.76): one subblock's addcmul pass in mm2d_compute (AMM_TERN), from the same pieces: per tile the
// pack of the sum to the scratch CB (43.3), the x b pass (a copy pass 59 with its second operand's unpack 16), a's
// unpack in the dest-reuse add (16), with s != 1 one SFPU pass over the tile (HARDTANH's 210 [M]: a one-op SFPU pass,
// load / op / store per row, act_ab), per pass the configuration switches and the matmul re-init (370) [A: BANDS-
// measured pieces, the 2D kernel's pass not measured; DESIGN 2.61]
double tern_sub_cycles(double tiles, bool scalar) {
    return tiles * (43.3 + 59.0 + 16.0 + 16.0 + (scalar ? 210.0 : 0.0)) + 370.0;
}
// NAT27 (DESIGN.md 2.111): the 2D row-major last block, measured in place (QB2 TTOP 2026-12-21 job t20261221T120951,
// mm2d_compute with last-block markers, HiFi2 fp32 Dst, bf8 weight, bf16 output; sub86o / sub84 at pc 4,11 / 6,8 /
// 4,16, 1 x 1 and 1 x 4 subblocks, kd 4 / 8 / 16). Per subblock the reload of its fp32 partials into Dst (copy_block
// with its two source reconfigurations and the matmul re-init) runs before the subblock's matmul on the same Dst
// acquire, so it is serial with the pairs: the unpack thread's subblock period is R(t) + pairs x pair, R(t) =
// C_RLD_SB + C_RLD_TILE t (1 tile 327, 4 tiles 716-725); bf16 partials (dst16) RELOAD_D16_SAVE less per tile [M,
// ISR-7]. Per subblock row the fast untilize (amm_rm::untilize_rows) and the matmul's re-init after it add
// C_RMU2_CALL + C_RMU2_TILE W to the row period (W 8 / 11 / 16: 763 / 901 / 1106-1119). Five row periods (W 8 / 11 /
// 11 / 16 / 16; 4261, 10130, 7324, 8079, 6022) within 0.5 %. The tiled output's reload (reload_cycles, MEAS_cp s4 /
// s12) and the other families' untilize (RM_U_*: BANDS / 1D zones) are not re-measured here and stay.
constexpr double C_RLD_SB = 130.0, C_RLD_TILE = 197.0, C_RMU2_CALL = 420.0, C_RMU2_TILE = 43.0;
double rm2d_reload_cycles(int64_t nsub, int64_t tiles, bool dst16) {
    return C_RLD_SB * double(nsub) + (C_RLD_TILE - (dst16 ? C::RELOAD_D16_SAVE : 0.0)) * double(tiles);
}
// HELD (NAT27, DESIGN.md 2.111): default off, debug hook 2D_RMBLK=1 opts in (A / B): alone it moves 48 of the 332
// set's row-major picks (unmeasured); it lands with the busiest-door term of NoC1's row writes (NAT21-1). Read once per
// debug::set generation, per thread
bool rm2d_measured() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("2D_RMBLK", "") == "1";
        gen = g;
    }
    return on;
}
// NAT27: the busiest-bank door term off for NoC0 row writers (debug hook RM_GD0=0: on for both NoCs, as before)
bool rm_noc0_nobank() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("RM_GD0", "") != "0";
        gen = g;
    }
    return on;
}
double rm_untilize_cycles(int64_t W, int64_t rows, bool fast, bool mm) {
    return RM_U_CALL + (mm ? RM_U_REINIT : 0.0) + double(W * rows) * (fast ? RM_U_TILE : RM_U_TILE_COPY);
}
namespace {
// mm2d_compute's untilize of one subblock row (sh tile rows x pcn tiles) of a row-major output (NAT20; blk_pre's rm_uc,
// and PLAN1's row-major floor in the chooser)
double rm2d_untilize_row_cycles(int64_t pcn, int64_t sh, int64_t sw, double osc) {
    const bool fast = osc <= 1.0 && pcn >= 2 && (sh == 1 || sw == pcn);
    double uc = rm_untilize_cycles(pcn, sh, fast, true);
    if (fast && rm2d_measured()) {  // NAT27: the 2D fast untilize's share of the row period, measured (held)
        uc = C_RMU2_CALL + C_RMU2_TILE * double(pcn * sh);
    }
    // NAT23 probe (DESIGN.md 2.99.3, debug hook 2D_RMU="A:B"): mm2d_compute's untilize per subblock row priced as
    // A + B per tile instead (the BANDS-measured RM_U_* constants; Galaxy 298223 q27_o_p512 zones C_RMR 2D W 14:
    // 868 / 1284 / 1162 cycles on TRISC 0 / 1 / 2 against 3190 priced); A / B only until the 2D fit lands
    if (const auto h = debug::get("2D_RMU"); h && !h->empty()) {
        const auto c = h->find(':');
        uc = std::stod(h->substr(0, c)) + double(pcn * sh) * std::stod(h->substr(c + 1));
    }
    return uc;
}
}  // namespace
double rm_row_issue_cycles(int64_t runs) { return 8.0 * C::C_WPG + 32.0 * double(runs) * C::C_ISS1_REQ; }
double door_loc_cyc(double req_bytes, int64_t regions, bool write, double f) {
    // GDDR1 (DESIGN.md 2.85): a tile row's writes at one bank are its 4 datum rows (d, d + 8, d + 16, d + 24: each its
    // own 8 KB DRAM row at ROWB >= 8 KB) per writing region in flight
    return noc::gddr::rows_locality_cycles(uint32_t(req_bytes), int(4 * std::max<int64_t>(1, regions)), write, f);
}
double rm_door_seg_cycles(double seg_bytes, int64_t regions, double f) {
    return noc::wr_door_cyc(seg_bytes) + door_loc_cyc(seg_bytes, regions, true, f);
}
namespace {
// PLAN1 (planning time): rm_bank_conflict_ns's datum-row geometry. A bank-local address's bank is (b16 b15 b14 | b8)
// and its row b17+ (noc::gddr::touched's map), so inside one 16 KB-aligned window the bank changes only with b8 (every
// 256 B) and the row not at all: a window holding word addresses lo..hi touches BG0 = b8(lo), b8(hi), and both once
// hi - lo >= 256. Windows are taken in address order and a later window's row overwrites an earlier one's for the same
// bank, as touched keeps the last word's row: each segment in O(1) per window (it was every word through touched). A
// datum row at base = k 128 KB + res touches the banks of the row at res, each in row k + (its row at res), so the
// per-bank sums depend on res only: computed once per (segments, res) per thread.
struct RbcRes {
    std::array<double, 16> busy{};    // T_conf sums per bank (ns)
    std::array<uint32_t, 16> ro{};    // the bank's row at res (a row offset from k)
    std::array<uint8_t, 16> multi{};  // the bank holds two or more rows within one datum row
    uint16_t mask = 0;
};
struct RbcSegs {
    std::vector<std::pair<uint64_t, uint32_t>> segs;  // (offset in the datum row, bytes)
    std::vector<std::array<double, 2>> seg_t;         // per segment: T_conf (write) and t_bus, ns
    double bus_row = 0;                               // the datum row's t_bus sum (ns)
    std::unordered_map<uint64_t, RbcRes> res;
    const RbcRes& at(uint64_t r) {
        if (const auto it = res.find(r); it != res.end()) {
            return it->second;
        }
        constexpr uint64_t WIN = uint64_t(1) << 14;
        RbcRes R;
        std::array<uint8_t, 16> seen{};
        for (size_t si = 0; si < segs.size(); ++si) {
            const uint64_t a = r + segs[si].first;
            const uint64_t wa0 = a / 64 * 64, wa1 = (a + std::max<uint32_t>(segs[si].second, 1) - 1) / 64 * 64;
            uint16_t mask = 0;
            std::array<uint32_t, 16> rw{};
            for (uint64_t w0 = wa0 / WIN * WIN; w0 <= wa1; w0 += WIN) {
                const uint64_t lo = std::max(wa0, w0), hi = std::min(wa1, w0 + WIN - 64);
                const int hb = int((w0 >> 14) & 7) << 1;
                const uint32_t row = uint32_t(w0 >> 17);
                const int b_lo = hb | int((lo >> 8) & 1), b_hi = hb | int((hi >> 8) & 1);
                mask |= uint16_t(1u << b_lo) | uint16_t(1u << b_hi);
                rw[b_lo] = row;
                rw[b_hi] = row;
                if (hi - lo >= 256) {
                    mask |= uint16_t(3u << hb);
                    rw[hb] = row;
                    rw[hb | 1] = row;
                }
            }
            for (uint16_t m = mask; m != 0; m &= uint16_t(m - 1)) {
                const int b = __builtin_ctz(m);
                R.busy[b] += seg_t[si][0];
                if (!seen[b]) {
                    seen[b] = 1;
                    R.ro[b] = rw[b];
                } else if (rw[b] != R.ro[b]) {
                    R.multi[b] = 1;
                }
            }
            R.mask |= mask;
        }
        return res.emplace(r, R).first->second;
    }
};
}  // namespace

double rm_bank_conflict_ns(int64_t rows, int64_t Nt, int64_t pcn, double ob, int64_t regions, bool perm) {
    // (memo: the planner prices the same output geometry at every candidate's clock. PLAN1: keyed on what the value
    // depends on: rows and regions only through reg and pcm, pcn only without perm)
    const int64_t mt = internal::cdiv(rows, int64_t(32)), reg = std::max<int64_t>(1, std::min(regions, mt));
    const int64_t pcm = internal::cdiv(mt, reg);
    const int64_t pcn_k = perm ? 0 : pcn;
    struct Key {
        int64_t reg, pcm, Nt, pcn, ob64;
        bool perm;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = 0x9E3779B97F4A7C15ull;
            for (const int64_t v : {k.reg, k.pcm, k.Nt, k.pcn, k.ob64, int64_t(k.perm)}) {
                h = (h ^ uint64_t(v)) * 0x100000001B3ull;
                h ^= h >> 29;
            }
            return size_t(h);
        }
    };
    static thread_local std::unordered_map<Key, double, KeyHash> memo;
    const Key key{reg, pcm, Nt, pcn_k, int64_t(ob * 64.0), perm};
    if (const auto it = memo.find(key); it != memo.end()) {
        return it->second;
    }
    // the segments of one datum row: perm, one per tile (32 datums); else one per column block of pcn tiles
    using SKey = std::tuple<int64_t, int64_t, int64_t, bool>;
    static thread_local std::map<SKey, RbcSegs> seg_memo;
    if (seg_memo.size() >= 256) {  // (bounded; the values do not depend on what is kept)
        seg_memo.clear();
    }
    auto [sit, fresh] = seg_memo.try_emplace(SKey{Nt, pcn_k, int64_t(ob * 64.0), perm});
    RbcSegs& S = sit->second;
    if (fresh) {
        if (perm) {
            for (int64_t n = 0; n < Nt; ++n) {
                S.segs.emplace_back(uint64_t(n) * 32 * uint64_t(ob), uint32_t(32.0 * ob));
            }
        } else {
            for (int64_t c0 = 0; c0 < Nt; c0 += pcn) {
                S.segs.emplace_back(uint64_t(c0) * 32 * uint64_t(ob), uint32_t(double(std::min(pcn, Nt - c0) * 32) * ob));
            }
        }
        for (const auto& [off, by] : S.segs) {
            S.seg_t.push_back({noc::gddr::t_conf_ns(by, true), noc::gddr::t_bus_ns(by)});
            S.bus_row += S.seg_t.back()[1];
        }
    }
    const uint64_t rowb = uint64_t(Nt) * 32 * uint64_t(ob);  // a datum row's page (Nt x 32 datums; 64 B multiple)
    constexpr uint64_t SET = uint64_t(1) << 17;
    // Two distinct rows per bank = first row + a flag (the set's size >= 2). Every sum is of integer ns (T_BURST 1,
    // T_conf whole ns), so the totals are exact and the result bit-identical to the word walk (scratchpad/plan1/
    // rbc_check: the head's function vs this one over a grid of keys)
    std::array<double, 16> busy{};
    std::array<uint64_t, 16> row0{};
    std::array<uint8_t, 16> nrow{};  // 0: no row yet, 1: one row (row0), 2: two or more distinct rows
    double bus = 0, n = 0;
    for (int64_t r = 0; r < reg; ++r) {
        const int64_t t = r * pcm;  // the region's first tile row: its rows of bank 0 are pages 4 t .. 4 t + 3
        for (int64_t j = 0; j < 4; ++j) {
            const uint64_t base = uint64_t(4 * t + j) * rowb;
            const RbcRes& R = S.at(base % SET);
            const uint64_t k = base / SET;
            for (uint16_t m = R.mask; m != 0; m &= uint16_t(m - 1)) {
                const int b = __builtin_ctz(m);
                busy[b] += R.busy[b];
                const uint64_t row = k + R.ro[b];
                if (R.multi[b]) {
                    nrow[b] = 2;
                } else if (nrow[b] == 0) {
                    row0[b] = row;
                    nrow[b] = 1;
                } else if (nrow[b] == 1 && row != row0[b]) {
                    nrow[b] = 2;
                }
            }
            bus += S.bus_row;
            n += double(S.segs.size());
        }
    }
    double worst = bus;
    for (int b = 0; b < 16; ++b) {
        if (nrow[b] >= 2) {
            worst = std::max(worst, busy[b]);
        }
    }
    const double v = n > 0 ? worst / n : 0.0;
    memo.emplace(key, v);
    return v;
}
double rm_door_rows_cycles(int64_t rows, int64_t Nt, int64_t pcn, double ob, int64_t regions, double f, bool perm,
                           bool bank) {
    // NAT21: each request's door time is at least its share of the busiest GDDR bank's row cycles (rm_bank_conflict_ns)
    // NAT27: not for NoC0 writers (bank = false): NAT21-1's NoC0 probes (Galaxy 296670 / 297321) and QB2's sub86o pc
    // 6,8 (t20261221T115108: 4 MB in 6 compute-paced rows, each row's writes issued in 2.08 k cycles and the last one
    // fenced 3.2 k after its start, under 18.7 cycles a 512 B request a door where the bank term prices 27.4) hold
    // the writers' own issue rate: the premise (a full row cycle per request in a bank with two rows open) is
    // refuted (GDDR1 296529); on NoC1 the term stays until the busiest door-column link term lands (NAT21-1)
    const double gd = bank ? rm_bank_conflict_ns(rows, Nt, pcn, ob, regions, perm) * f : 0.0;
    if (perm) {
        return double(internal::cdiv(rows, int64_t(8))) * double(Nt) *
               std::max(rm_door_seg_cycles(32.0 * ob, regions, f), gd);
    }
    const int64_t nbx = internal::cdiv(Nt, pcn), wl = Nt - (nbx - 1) * pcn;
    const double per_row = double(nbx - 1) * std::max(rm_door_seg_cycles(double(pcn * 32) * ob, regions, f), gd) +
                           std::max(rm_door_seg_cycles(double(wl * 32) * ob, regions, f), gd);
    return double(internal::cdiv(rows, int64_t(8))) * per_row;
}

// NAT-4: transpose_a's pass (tt-metal's transpose_tile_block, 4 tiles per Dst acquire): per tile the packer's tile pack
// (59 cycles, the copy-out pack of bias_sub_cycles) bounds the unpack-with-transpose and the datacopy it overlaps;
// per block the two reconfigurations and the matmul re-init (C_TR_BLK). [A] until tra_probe measures them.
// (C_TR_BLK 120: PROVENANCE UNKNOWN beyond DESIGN §2.24's "[A]"; C_TR_TILE 59 = the copy-out pack.)
double tra_pass_cycles(double n) {
    constexpr double C_TR_TILE = 59.0, C_TR_BLK = 120.0;
    return n * C_TR_TILE + C_TR_BLK;
}

// The launch around the span (us): the traced launch floor of an empty program_2d-shaped program or the span plus the
// per-op overhead, whichever is larger (FLOOR_*, OVH_*: MEAS_dm s6; DESIGN §1.10). estimate() also floors it by the
// dispatch with binaries (FLR, DESIGN §2.27).
// PIN-1 (DESIGN.md 2.48): the launch floor and the per-op overhead are the dispatcher's and the kernels' RISC work
// (AICLK), measured at 1.35 GHz: scaled to the call's clock f (noc::at_clock_us, no fixed part inside a trace)
// the traced launch floor alone (FIT-3b's 1D period floors its parts by it), PIN-1 as period()
double launch_floor(uint32_t cores, double f) {
    return noc::pin1_enabled() ? noc::at_clock_us(C::FLOOR_A + C::FLOOR_B * cores, 0.0, f) : C::FLOOR_A + C::FLOOR_B * cores;
}
double period(double span, uint32_t cores, double f) {
    if (!noc::pin1_enabled()) {  // held (PIN1=1 opts in): the measured times, bit for bit as before
        return std::max(C::FLOOR_A + C::FLOOR_B * cores, span + C::OVH_A + C::OVH_B * cores);
    }
    return std::max(noc::at_clock_us(C::FLOOR_A + C::FLOOR_B * cores, 0.0, f),
                    span + noc::at_clock_us(C::OVH_A + C::OVH_B * cores, 0.0, f));
}

namespace {
// PSF step 5 (DESIGN.md 2.36): simulate's f- and rho-dependent constants (its setup, unchanged), shared by simulate and
// the closed form (sched)
// Per-block terms (times in us at f; fk = f 1e3 cycles per us): tpg0 / tpg_ / tpg_first one in0 page at the shared
// rate / the steady rate / block 0's rate; L0 / L1 the in0 / in1 first-response latency; rd1 the in1 block read,
// rd1_own the reader's own floor (link, requests), q1 the share of the block left when Q_RD reads are in flight; iss1
// the in1 issue; mc0 / mc1 / fl0 / fl1 the multicasts and flags; sem a semaphore packet; resp1 / ovP PF4's response
// overlap; rx_s0 / rx_s1 the RX_S factors; t_blk a block's compute; reload the partials reload; w a subblock's write;
// out_door the routed output phase; iss0pg the in0 issue per page (cycles); res the first packet's reservation; p_ a
// page's flits on the row links.
struct Blk {
    int64_t Mt, Kt, Nt, pcm, pcn, ibw, sh, sw, nobm, nobw, nob, nbx, nby, cores, nb, nslot1, nslot0, nbt, nsub, n0, n0s;
    bool din, dout, tr;
    std::string dtype;
    double fk, atb, tpg0, tpg_first, tpg_, L0, L1, rd1, rd1_own, q1, iss1, mc1, fl1, sem, resp1, ovP, rx_s0, rx_s1;
    double mc0, fl0, h0, cyc, t_blk, rl_cyc, reload, tiles, osc, w, out_door, iss0pg, res, p_;
    double t_tra = 0;  // FIT4: transpose_a's pass (us at f; 0 without tra), before the in1 wait
    double fence = 0;  // KRN: the posted output's fence after the writer's last page (us at f; 0: acked or L1 output)
    R1Conc r1;  // W32B I1CONC: rd1 at a read concurrency (untransposed strips; else full = rd1)
    double ra0 = 0;  // W32B RA0: the read-ahead block 0's extra read (us at f; 0 for the stock sender)
    double bias_lat = 0;  // PLN2 (PLN-2): the in1 sender's bias read, credits, multicast and flag after its K loop (us)
    int64_t tw = 32;  // NAT8: the weight tile's width (Cfg::tw)
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul's reads in in0 pages (atb bytes): the row's per piece (after each K
    // block but the last) and one core's last piece; the pass's cycles per subblock; the operands' DRAM bytes
    double tern_pg = 0, tern_core_pg = 0, tern_cyc = 0, tern_bytes = 0;
    // NAT20 (DESIGN.md 2.82 "Price"): a row-major output: the last block's units are its rm_nsr subblock rows, each
    // followed by its untilize (rm_u, us at f); w is then the writer's issue per subblock row and out_door the row
    // segments' busiest door (rm_door_rows_cycles)
    bool rm = false;
    int64_t rm_nsr = 0;
    uint32_t rm_wb = 0;
    double rm_u = 0;
};

// P6: blk_consts split into its AICLK-independent part (BlkPre: the shapes, the cycle counts, the in1 strip shape and
// door requests; built once per configuration) and its evaluation at (f, rho) (blk_at: a few divisions). The same
// operations in the same order as before: the same values.
struct BlkPre {
    Blk b;  // the f- and rho-independent fields
    Io io;
    double bal = 0, cap = 0, B0 = 0, mc0c = 0, mccol0 = 0, fl0c = 0, mc1c = 0, mccol1 = 0, fl1c = 0, npk1 = 0;
    double tb_c = 0, blk_cyc = 0, wc = 0, odc = 0, resc = 0, pgc = 0, fencec = 0, k0 = 1, effr = 1;
    double tra_cyc = 0;  // FIT4: transpose_a's pass (cycles)
    double rm_uc = 0;  // NAT20: one subblock row's untilize (cycles)
    double bias_x = 0, bias_xb = 0;  // PLN: the bias read's split per K block (cycles; channel bytes-equivalent)
    double i0l0 = 0, i0l = 0;  // R2D2 (R2D-1): the tt in0 senders' shard reads' busiest link, block 0 / later (cycles)
    double bias_rdc = -1, bias_mcc = 0, bias_nrd = 1;  // PLN2 (PLN-2): the bias read's issue and multicast (cycles)
    int64_t ovb = 0, ovr = 0;
    bool resp = false;
    std::shared_ptr<const In1Pre> in1;  // P7: the per-thread In1Pre (in1_pre_shared), not a fresh one per configuration
    In1Shape shp{};
};

BlkPre blk_pre(uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, uint32_t w_tb, const std::string& fid, const Cfg& cfg,
               const Io& io, const std::string& dtype_in) {
    BlkPre p;
    Blk& b = p.b;
    p.io = io;
    const int64_t Mt = Mt_, Kt = Kt_, Nt = Nt_;
    b.Mt = Mt;
    b.Kt = Kt;
    b.Nt = Nt;
    const int64_t pcm = cfg.pcm, pcn = cfg.pcn, ibw = cfg.ibw, sh = cfg.sh, sw = cfg.sw;
    b.pcm = pcm;
    b.pcn = pcn;
    b.ibw = ibw;
    b.sh = sh;
    b.sw = sw;
    b.tw = cfg.tw;  // NAT8
    const int64_t nobm = std::max<uint32_t>(1, cfg.nob), nobw = std::max<uint32_t>(1, cfg.nobw);
    const int64_t nob = nobm * nobw;  // output blocks per core (M x N)
    const int64_t nbx = cdiv(Nt, pcn * nobw), nby = cdiv(Mt, pcm * nobm);
    const int64_t cores = nbx * nby;
    b.nobm = nobm;
    b.nobw = nobw;
    b.nob = nob;
    b.nbx = nbx;
    b.nby = nby;
    b.cores = cores;
    int64_t nb = Kt / ibw;
    b.nb = nb;
    // nslot rules (DESIGN §2.4 CB depths): in1 3 slots with the read-ahead sender (nb >= 3), in0 3 slots with the amm
    // sender (nb >= 3) if the CBs (in0 / in1 slots, output + partials, the padded output slots, bias) fit the budget,
    // else double buffering. The program builds the same depths (program_2d), so this is a fact, not a choice here.
    const int64_t dbuf = nb > 1 ? 2 : 1;
    const bool ra = cfg.read_ahead;
    const int64_t nslot1 = ra ? in1_slots(nb) : dbuf;
    int64_t nslot0 = cfg.in0_amm ? in1_slots(nb) : dbuf;
    if (nslot0 > dbuf && double(pcm * ibw * nslot0 * cfg.atbv() + pcn * ibw * nslot1 * w_tb) + double(pcm * pcn) * out_l1(cfg.ocbv(), cfg.th, cfg.tw) +
                             double(pcm * (cdiv(pcn, cfg.sw) * cfg.sw - pcn) * cfg.ocbv()) +
                             (cfg.bias ? double(pcn * cfg.bias_tb + cfg.sh * cfg.sw * 4096 * cfg.tw / 32) : 0.0) + cfg.tern_cb() +
                             cfg.rm_cb() >
                             double(cfg.budget)) {  // + the output CB's padded slots (program_2d pcno_cb; VOC) + NAT bias CBs
        nslot0 = dbuf;
    }
    b.nslot1 = nslot1;
    b.nslot0 = nslot0;
    const bool din = io.din, dout = io.dout;
    b.din = din;
    b.dout = dout;
    const std::string dtype = dtype_in.empty() ? tb_name(w_tb) : dtype_in;
    b.dtype = dtype;
    const bool tr = cfg.tr;
    b.tr = tr;
    // GCL5 (C9, DESIGN.md 2.76): every core's in0 RISC reads its block of a and b (or b's row) in nb - 1 pieces (one
    // after each K block but the last; all after the only one when nb = 1) into the DRAM channels the in0 rows read
    // from: per piece the row's bytes are more of the row's stream (in in0 pages, priced at the stream's page time);
    // one core's last piece is read before the last block's passes. The pass itself per subblock (tern_sub_cycles).
    if (cfg.tern) {
        const double core_b = double(pcm * pcn) * cfg.ta_tb + double(cfg.tern == 2 ? pcn : pcm * pcn) * cfg.tbb;
        const double pieces = double(std::max<int64_t>(1, nb - 1));
        b.tern_pg = double(nbx) * core_b / pieces / double(cfg.atbv());
        b.tern_core_pg = core_b / pieces / double(cfg.atbv());
        b.tern_cyc = tern_sub_cycles(double(sh * sw), !cfg.tern_s1);
        b.tern_bytes = core_b * double(cores);
    }
    // PLN (DESIGN §2.50; FAB's open item, §2.41 item 4): the fused bias read under the fabric bit. The in1 sender reads
    // its pcn bias tiles after the K loop (mm2d_in1_sender_writer FUSE_BIAS: once per program, or once per output block
    // with more than one output block in N) and holds its RISC on their read barrier before multicasting them. The
    // transposed program reads on NoC1, so under the bit each tile is rd1_pieces(bias_tb) <= 1 KiB commands (amm_read_acc):
    // each further piece its plain issue (RD1_WS_PLAIN) and its header flit on the link, and the tile's channel time at
    // the smaller request's efficiency (req_eff). That increment holds the in1 chain once per read: priced in the in1
    // RISC's issue spread over the K blocks of the reads it follows (nob x nb per core). Untransposed 2D and 1D read the
    // bias on NoC0 (whole). The bias read itself: PLN2 (DESIGN.md 2.54, bias_rdc below).
    if (cfg.bias && tr && fabric_bit() && rd1_ws() >= 0.0 && double(cfg.bias_tb) > double(RD1_MAX)) {
        const double btb = double(cfg.bias_tb), pc = double(rd1_pieces(btb));
        const double nrd = nobw > 1 ? double(nob) : 1.0;            // reads per core
        const double per = nrd * double(pcn) / double(nob * nb);  // bias tiles per K block
        p.bias_x = per * (pc - 1.0) * (rd1_ws() + double(noc::FLIT) / noc::LINK_B);
        p.bias_xb = per * btb * (1.0 / req_eff(double(RD1_MAX)) - 1.0 / req_eff(btb));
    }
    const int64_t nt0 = cfg.nt0, Nt_full = cfg.Nt_full ? cfg.Nt_full : Nt;
    // ---- in0
    const int64_t n0 = pcm * ibw;
    b.n0 = n0;
    const double atb = cfg.atbv();  // activation bytes per page (NAT: the input's dtype)
    b.atb = atb;
    p.B0 = double(n0) * atb;
    if (din) {
        p.bal = in0_bank_balance(Mt, Kt, ibw, nb);
        p.cap = in0_cap_bclk(nby, tr);
        b.L0 = C::L_PAGE_DRAM;
    } else {
        b.L0 = C::L_PAGE_L1;
    }
    double x2s = 0.0;  // (MC_2S_OV: replaced by rx_s)
    // RX_S applies only when both multicasts exist (more than one row and one column)
    const double rx_s = (nby > 1 && nbx > 1) ? C::MC_RX_S : 0.0;
    // the in0 multicast's reservation: the west sender reserves from NoC1's wrong corner (H_WRONG, ~704 cycles per
    // multicast, DESIGN §2.4 in0 sender); transposed, the row-0 sender reserves its own column's span, nbx - 1 hops
    double h0 = C::H_WRONG;
    if (tr) {
        h0 = double(std::max<int64_t>(1, nbx - 1));
    }
    b.n0s = 1;
    b.h0 = h0;
    p.mc0c = mcast_us(p.B0, nbx - 1, h0, 1e-3, x2s);  // (cycles: at f = 1e-3, f * 1e3 = 1)
    p.fl0c = nbx > 1 ? flag_us(tr ? h0 : C::H_WRONG, 1e-3) : 0.0;
    b.rx_s0 = tr ? 0.0 : rx_s;
    b.rx_s1 = tr ? rx_s : 0.0;
    p.mccol0 = (tr && nby > 1 && nbx > 1) ? p.B0 / 16384 * C::MC_COL_RX : -1.0;  // MC_COL_X
    // ---- in1
    const double B1 = double(ibw * pcn * w_tb);
    p.tb_c = double(pcm * pcn * ibw) * cfg_pair_cycles(dtype, cfg, fid, w_tb, ibw) + c_blk(sh * sw, nb);
    // PRV-2 / PRV-3: the die's physical columns (cfg.out_px, set on every candidate with a known die; else the
    // default die's, noc::Die's east-anchor rule)
    static const std::vector<int> px_default = noc::Die().phys_x;
    p.in1 = in1_pre_shared(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, cfg.il, cfg.trb, Kt, cfg.l1b, cfg.l1shr, cfg.l1shc,
                           cfg.out_perm, tr, cfg.out_px.empty() ? &px_default : &cfg.out_px);
    if (!p.in1->generic) {
        p.shp = p.in1->s;  // (In1Pre's s is this in1_shape call at f = 1: the same value)
    }
    b.L1 = C::L_RD_IN1;
    if (tr) {
        p.mc1c = mcast_us(B1, nby - 1, C::H_WRONG, 1e-3);
        p.fl1c = nby > 1 ? flag_us(C::H_WRONG, 1e-3) : 0.0;
    } else {  // MC_COL
        p.mc1c = mcast_col_us(B1, nby - 1, 1e-3);
        p.fl1c = 0.0;
    }
    // PLN2 (DESIGN.md 2.54, PLN-2): the fused bias read itself. After its K loop the in1 sender reads its pcn bias
    // tiles (pcn page issues, C_ISS1_REQ each, and one lone DRAM page's round trip), holds its RISC on their barrier,
    // waits for the receivers' bias credits (sent when their last in1 block landed: one semaphore packet) and
    // multicasts the pcn tiles with their flag (as an in1 block's mc1 / fl1); the receivers' compute waits for them at
    // the last block's first bias pass, the writers (the in1 sender's RISC, the receivers' writer) start after them
    if (cfg.bias) {
        const double bb = double(pcn) * double(cfg.bias_tb);
        p.bias_rdc = double(pcn) * C::C_ISS1_REQ;
        p.bias_mcc = tr ? mcast_us(bb, nby - 1, C::H_WRONG, 1e-3) : mcast_col_us(bb, nby - 1, 1e-3);
        p.bias_nrd = nobw > 1 ? double(nob) : 1.0;  // reads per core (FUSE_BIAS: per output block when nobw > 1)
    }
    p.npk1 = B1 / 16384;
    p.mccol1 = -1.0;
    // R2D (DESIGN §2.49, 2D_RXLAW): FIT2's receiver-port law (DESIGN §2.48 FIT2 piece 2; class H, probes N6-N8 P5h /
    // P5i): a multicast whose receivers also take another flow's packets lands at S = 1 + 0.5 f of its data time (B /
    // 64 B per cycle), f the share of its time the other flow interleaves at the receiver NIU. The row multicast's f is
    // the existing overlap min(1, the other window / the period) (rx_s0 / rx_s1 x mc, so rx_s = 0.5 x data / mc); the
    // column multicast's f (MC_COL_X) is the row multicast's duty over the block, min(1, mc / tb). No fitted constant.
    const bool rxlaw = rxlaw_enabled() && nby > 1 && nbx > 1;
    if (rxlaw) {
        if (!tr) {
            b.rx_s0 = 0.5 * (p.B0 / C::LINK_B_CLK) / std::max(1.0, p.mc0c);
        } else {
            b.rx_s1 = 0.5 * (B1 / C::LINK_B_CLK) / std::max(1.0, p.mc1c);
            p.mccol0 = 0.5 * (p.B0 / C::LINK_B_CLK) * std::min(1.0, p.mc1c / std::max(1.0, p.tb_c));
        }
    }
    // MC_COL_X: the column multicast's extra while in0 lands in the same receivers (MC_COL_RX per 16 KB); PF4 (DESIGN
    // §2.4 PF4, N16-1): with read-ahead the worst column's next-block responses that turn into its column at bank
    // endpoint rows 1 .. nby - 2 cross the multicast's links (resp_overlap: their bytes, and one response packet per
    // entering router per 16 KB multicast packet). No new constant.
    if (nby > 1 && !tr) {  // MC_COL_X
        if (nbx > 1) {
            p.mccol1 = rxlaw ? 0.5 * (B1 / C::LINK_B_CLK) * std::min(1.0, p.mc0c / std::max(1.0, p.tb_c))
                             : p.npk1 * C::MC_COL_RX;
        }
        if (nslot1 > 2) {  // PF4: the worst column's next-block responses on its multicast links
            const auto [ovb, ovr] = resp_overlap(pcn, nbx, nby, nt0, Nt, Nt_full, ibw, w_tb, cfg.il, cfg.out_perm);
            p.ovb = ovb;
            p.ovr = ovr;
            p.resp = true;
        }
    }
    // ---- compute: a K block = pcm pcn ibw pairs at the pair cost (CMO: max(math, pack) per subblock) + c_blk + C_NOCW
    // (multicore) + transpose_a's pass, SUMMED: one compute pipeline per core does them in turn (DESIGN §2.32)
    const double cyc = cfg_pair_cycles(dtype, cfg, fid, w_tb, ibw);
    b.cyc = cyc;
    p.blk_cyc = blk_compute_cycles(dtype, pcm * pcn * ibw, cyc, sh, sw, fid, w_tb, ibw, cfg.dst16, cfg.mmb,
                                   c_blk(sh * sw, nb) + (cores > 1 ? C::C_NOCW : 0.0), blkmax_enabled(), cfg.th, cfg.tw) +
                (cfg.tra ? tra_pass_cycles(double(pcm * ibw)) : 0.0);  // NAT-4: transpose_a
    p.tra_cyc = cfg.tra ? tra_pass_cycles(double(pcm * ibw)) : 0.0;
    b.nsub = n_subblocks(cfg);
    b.rl_cyc = nb >= 2 ? reload_cycles(pcm * pcn, cfg.dst16) : 0.0;
    if (cfg.rm && nb >= 2 && rm2d_measured()) {  // NAT27: the row-major last block's reload, measured (held: 2D_RMBLK=1)
        b.rl_cyc = rm2d_reload_cycles(b.nsub, pcm * pcn, cfg.dst16);
    }
    b.nbt = nob * nb;
    b.tiles = double(sh * sw);
    b.osc = cfg.osc();
    p.wc = writer_subblock_cycles(dout ? "dram" : "l1", b.tiles * b.osc, cores, nbx, nby, tr);
    p.odc = -1.0;
    // ISR-7 (DESIGN §2.25): a DRAM output with a known core geometry is priced on its routes: per subblock the write
    // issue (C_WPG per page) + the idle round trip (RTT_W_DRAM_CYC; none with the in-place weight's flush-only writer,
    // out_perm), and the output phase = the busiest door / link (out_write_cycles) from the first packed subblock
    // PRVB2 (DESIGN §2.45): an L1-sharded output with a known shard geometry: the writes' busiest link / ejection port
    // paces the output phase (the writer table keeps the per-subblock issue). The bounds (LbGrid) leave it out: smaller,
    // so they stay bounds
    if (!dout && nob == 1 && io.out_sg && !cfg.out_px.empty() && owl1_enabled()) {
        p.odc = out_l1_link_cycles(uint32_t(Mt), uint32_t(Nt), uint32_t(pcm), uint32_t(pcn), tr, cfg.nt0,
                                   cfg.Nt_full ? cfg.Nt_full : uint32_t(Nt), cfg.out_perm, cfg.out_px, io.out_sg,
                                   2048.0 * b.osc);
    }
    // R2D2 (DESIGN §2.56, R2D-1): the tt in0 senders' reads of an L1-sharded input on their routes (in0_l1_link_cycles):
    // the busiest link or port bounds every sender's block read (blk_at: its page time)
    if (!din && io.in_sg && !cfg.in0_amm && !cfg.out_px.empty() && i0rt_enabled()) {
        const auto [l0, l] = in0_l1_link_cycles(uint32_t(Mt), uint32_t(Kt), uint32_t(pcm), uint32_t(ibw), tr, cfg.out_px,
                                                io.in_sg, cfg.atbv());
        p.i0l0 = l0;
        p.i0l = l;
    }
    if (dout && nob == 1 && C::out_links() && !cfg.out_px.empty()) {
        // KRN (DESIGN.md 2.41): posted pages: a flush per subblock, no ack round trip (the fence closes the kernel)
        p.wc = C::C_WPG * b.tiles * b.osc + ((cfg.out_perm || posted_out(io, dout)) ? 0.0 : C::RTT_W_DRAM_CYC);
        p.odc = out_write_cycles(uint32_t(Mt), uint32_t(Nt), uint32_t(pcm), uint32_t(pcn), tr, cfg.nt0,
                                 cfg.Nt_full ? cfg.Nt_full : uint32_t(Nt), cfg.out_perm, cfg.out_px, 2048.0 * b.osc);
    }
    b.iss0pg = C::C_ISS0_PG();
    // KRN RD1_SPLIT: the in0 sender reads on NoC1 (untransposed): each page in rd1_pieces(atb) commands of <= 1 KiB:
    // the issue per command, each command's header flit, the channel at the smaller request's efficiency (req_eff)
    p.k0 = (din && rd1_split() && (!tr || rd1_tr_reorient())) ? double(rd1_pieces(atb)) : 1.0;
    p.effr = p.k0 > 1.0 ? req_eff(std::min<double>(atb, RD1_MAX)) / req_eff(atb) : 1.0;
    b.iss0pg *= rd1_iss(p.k0, C::C_ISS0_PG());  // (RD1_WS: the stateful split)
    p.fencec = posted_out(io, dout) ? fence_cycles(pcm, pcn) : 0.0;
    if (cfg.rm) {  // NAT20 (DESIGN.md 2.82 "Price"): mm2d_compute's untilize per subblock row, amm_rm::block's writer
        b.rm = true;
        b.rm_nsr = pcm / sh;
        p.rm_uc = rm2d_untilize_row_cycles(pcn, sh, sw, b.osc);
        b.rm_wb = cfg.rm_wb;
        p.wc = double(sh) * rm_row_issue_cycles(rm_runs(pcn, cfg.rm_wb));
        p.odc = 0.0;  // (blk_at: the row segments' door at f)
    }
    p.resc = C::MC_PR_CYC() + C::MC_PR_HOP * b.h0;  // the in0 multicast's first packet with its reservation
    // MC_RESP_PG (N1): each in0 page landing on the row links during the multicast costs its flits (33 for 2 KB),
    // no threshold; _noc.Sim gives 29.9 per page vs W8's median 30 (DESIGN §2.18 "2D in0 landing")
    p.pgc = p.k0 > 1.0 ? p.k0 * double(noc::flits(std::min<double>(atb, RD1_MAX))) : double(noc::flits(atb));
    return p;
}

// NAT25 (DESIGN.md 2.99.4): the DRAM output's write requests' TDP activity (clk::k_wreq a request, on top of the bytes):
// a tiled output one request a tile page; a row-major output one a datum row per column block (amm_rm::block: a block
// row is one request), or under the in-place weight's column map (rm_wb > 1) one per tile of the row (rm_runs)
double out_wreq_busy(const Blk& b) {
    if (!b.dout) {
        return 0.0;
    }
    const double reqs = b.rm ? double(b.Mt * 32) * double(internal::cdiv(b.Nt, b.pcn)) * double(rm_runs(b.pcn, b.rm_wb))
                             : double(b.Mt * b.Nt);
    return clk::k_wreq() * reqs;
}

Blk blk_at(const BlkPre& p, double f, double rho) {
    Blk b = p.b;
    const double fk = f * 1e3;
    b.fk = fk;
    // PIN-1 (DESIGN.md 2.48): the first-response latencies at f (blk_pre holds their 1.35 GHz values); a DRAM access's
    // GDDR part (noc::G_DOOR_NS) is fixed in time
    b.L0 = noc::at_clock_us(p.b.L0, b.din ? noc::G_DOOR_NS : 0.0, f);
    b.L1 = noc::at_clock_us(p.b.L1, noc::G_DOOR_NS, f);
    const int64_t nby = b.nby, n0s = b.n0s;
    const double atb = b.atb, B0 = p.B0;
    double agg = 0, r0;
    if (b.din) {
        // the in0 page rate (IN0_CONC, W7): the readers' aggregate (the column / row cap at f, at most 8 channels at
        // CH_PG_GBPS, times the bank balance) shared by 1 + (n - 1) rho concurrently reading rows (rho = their read
        // duty), at most one link; checked against zones k16k 7.86 / 5.55 vs 7.85 / 5.27 (DESIGN §2.4 Cost model)
        agg = std::min(p.cap * f, 8 * C::CH_PG_GBPS * p.effr) * p.bal;  // (KRN RD1_SPLIT: effr)
        const double conc = 1.0 + double(n0s * nby - 1) * std::min(1.0, rho);
        r0 = std::min(C::LINK_B_CLK * f, agg / conc);
    } else {
        r0 = atb * f / C::C_PG_L1;  // one request per page: issue-bound, the page's bytes per C_PG_L1 cycles
        r0 = in0_shard_cap(r0, p.io, b.pcm, b.ibw, nby, f);
    }
    const double tpg0 = atb / (r0 * 1e3);
    b.tpg0 = tpg0;
    b.tpg_ = tpg0;
    // IN0_FIRST_ALL (W8 job 220433 zones): block 0's reads share the cap among all rows (DESIGN §2.4 Cost model)
    b.tpg_first = b.din ? atb / (std::min(C::LINK_B_CLK * f, agg / double(n0s * nby)) * 1e3) : tpg0;  // IN0_FIRST_ALL
    if (p.i0l > 0.0 || p.i0l0 > 0.0) {  // R2D2 (R2D-1): an L1-sharded input's block read at least its busiest link's flits
        const double n0 = double(std::max<int64_t>(1, b.n0));
        b.tpg_ = std::max(b.tpg_, p.i0l / (n0 * fk));
        b.tpg_first = std::max(b.tpg_first, p.i0l0 / (n0 * fk));
    }
    b.mc0 = p.mc0c / fk;
    b.fl0 = p.fl0c / fk;
    if (p.mccol0 >= 0) {
        b.mc0 = b.mc0 + p.mccol0 / fk;
    }
    // ---- in1
    double in0_gbps = 0.0;
    if (b.din) {
        const double tb_ = p.tb_c / fk;
        in0_gbps = std::min(agg, double(n0s * nby) * B0 / (tb_ * 1e3));
    }
    const double req1 = in1_req_us(f, in0_gbps, atb);
    const In1Pre& q = *p.in1;
    b.r1 = R1Conc::of(q, f, req1, b.tr, true);  // W32B I1CONC (untransposed strips; full = In1Pre::eval)
    b.rd1 = b.r1.full;
    b.ra0 = (b.nslot1 > 2 && !q.generic && !q.il && ra0_enabled()) ? q.ra0 * b.rd1 : 0.0;  // W32B RA0
    const In1Shape shp = q.generic ? in1_shape(q.pcn, q.nbx, q.nt0, q.Nt, q.Nt_full, q.ibw, q.w_tb, q.il, q.trb, q.Kt,
                                               q.l1b, f, q.shr, q.shc, q.perm)
                                   : p.shp;
    // PF4: the reader's own floor (its column link, its requests one after another), without the shared caps
    b.rd1_own = std::max(double(shp.link) / (C::LINK_B_CLK * f * 1e3),
                         q.generic ? double(shp.nreq_max) * req1 : q.chain_us(f, req1));  // (FAB: split pieces)
    const int64_t nreq1 = shp.nreq_max;
    // IN1_PACED: a read-ahead issue waits until all but Q_RD of its requests have landed (the fraction q1 of the block
    // still in flight when it may go on). [A]: CP s6's in0 queue mechanism carried over to in1 (register SW, DESIGN
    // §2.0 "fitted or assumed residue")
    b.q1 = std::min(1.0, C::Q_RD / double(std::max<int64_t>(1, nreq1)));
    if (q.has_paths && qpath_enabled()) {  // PRV-3 (DESIGN §2.45): per request path, not the lumped Q_RD
        b.q1 = q.paths.q_frac;
    }
    b.iss1 = (q.generic ? C::C_ISS1_BLK + double(nreq1) * C::C_ISS1_REQ : q.iss_cyc()) / fk;  // (FAB: split pieces)
    if (p.bias_x > 0.0) {  // PLN: the bias read's split (blk_pre)
        b.iss1 += (p.bias_x + p.bias_xb / noc::ch_bclk(f)) / fk;
    }
    b.sem = C::PKT_CYC / fk;
    double mc1 = p.mc1c / fk;
    if (p.mccol1 >= 0) {
        mc1 += p.mccol1 / fk;
    }
    b.mc1 = mc1;
    b.fl1 = p.fl1c / fk;
    // PLN2 (PLN-2): the bias read's chain on the in1 sender (blk_pre); every read but the last holds the in1 chain
    // before the next output block's K loop (spread over the K blocks, as PLN's split)
    if (p.bias_rdc >= 0.0) {
        b.bias_lat = std::max(p.bias_rdc / fk + noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, f), b.sem) +
                     p.bias_mcc / fk + b.fl1;
        if (p.bias_nrd > 1.0) {
            b.iss1 += b.bias_lat * (p.bias_nrd - 1.0) / double(b.nob * b.nb);
        }
    }
    b.resp1 = 0.0;
    b.ovP = 0.0;
    if (p.resp) {  // PF4: the overlapping response bytes' link time (resp1, ovL) and the per-packet cap (ovP)
        b.resp1 = double(p.ovb) / C::LINK_B_CLK / fk;
        b.ovP = p.npk1 * double(p.ovr) / C::LINK_B_CLK / fk;
    }
    b.t_blk = p.blk_cyc / fk;
    b.t_tra = p.tra_cyc / fk;
    b.reload = b.rl_cyc / fk;
    b.w = p.wc / fk;
    b.out_door = p.odc >= 0 ? p.odc / fk : 0.0;
    b.fence = p.fencec / fk;
    if (b.rm) {  // NAT20: the untilize and the row segments' busiest door (DRAM output; L1 rows have no door)
        b.rm_u = p.rm_uc / fk;
        // NAT27: the writers' NoC (mm2d_program: the in1 sender / receiver-writers on NoC1 transposed, else NoC0)
        b.out_door = b.dout ? rm_door_rows_cycles(b.Mt * 32, b.Nt, b.pcn, 2.0 * b.osc, b.nby, f, b.rm_wb > 1,
                                                  b.tr || b.rm_wb > 1 || !rm_noc0_nobank()) / fk : 0.0;
    }
    // res: the multicast's first packet; pages landing after it slow the rest (mc_pend in simple_span)
    b.res = b.nbx > 1 ? std::min(b.mc0, p.resc / fk) : 0.0;
    b.p_ = p.pgc / fk;
    return b;
}

Blk blk_consts(uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, uint32_t w_tb, const std::string& fid, const Cfg& cfg, const Io& io,
               double f, const std::string& dtype_in, double rho) {
    return blk_at(blk_pre(Mt_, Kt_, Nt_, w_tb, fid, cfg, io, dtype_in), f, rho);
}


// AMM_2D_SCHED (compile-time, off in the op): PSF step 5's symbolic max-plus step (period matrix, Howard's algorithm),
// an offline check against simulate; superseded on the price path by P6's simple_span (DESIGN §2.36, §2.37).
#if AMM_2D_SCHED  // PSF step 5 in progress: the closed form, built by the check harness only
// the tropical (max-plus) scalar of the symbolic step: a value and its form max_i (x_i + w[i]) over the period state
constexpr int NS = 20;
struct TV {
    double v = NEG;
    std::array<double, NS> w;
    std::array<uint8_t, NS> cm, cx;  // the period-dependent terms on each entry's path: PF4's m, the RX_S cross term
};
inline double val(double x) { return x; }
inline double val(const TV& x) { return x.v; }
inline double mx(double a, double b) { return a > b ? a : b; }
inline TV mx(const TV& a, const TV& b) {
    TV r;
    r.v = a.v > b.v ? a.v : b.v;
    for (int i = 0; i < NS; ++i) {
        const bool l = a.w[i] > b.w[i];
        r.w[i] = l ? a.w[i] : b.w[i];
        r.cm[i] = l ? a.cm[i] : b.cm[i];
        r.cx[i] = l ? a.cx[i] : b.cx[i];
    }
    return r;
}
inline TV operator+(const TV& a, double c) {
    TV r;
    r.v = a.v + c;
    for (int i = 0; i < NS; ++i) {
        r.w[i] = a.w[i] + c;
    }
    r.cm = a.cm;
    r.cx = a.cx;
    return r;
}
// a period-dependent term on every path of x (its count: the exact cycle equation of mechanisms 1 and 2)
inline void tag_m(double&) {}
inline void tag_x(double&) {}
inline void tag_m(TV& x) {
    for (auto& c : x.cm) {
        ++c;
    }
}
inline void tag_x(TV& x) {
    for (auto& c : x.cx) {
        ++c;
    }
}
inline TV operator-(const TV& a, double c) { return a + (-c); }
template <class T>
T cst(double c);
template <>
inline double cst<double>(double c) {
    return c;
}
template <>
inline TV cst<TV>(double c) {  // a constant: no dependence on the state (used only before the slots gate, k < nslot)
    TV r;
    r.v = c;
    r.w.fill(NEG);
    r.cm.fill(0);
    r.cx.fill(0);
    return r;
}

// simulate's state between block iterations (k: the next block); times are T (double, or TV in the symbolic step)
template <class T>
struct St {
    T risc1, stream1, r1n, risc0, stream0, r0n, wd;
    T ce[3], cs[3];       // C_end / Cs_end of blocks k-1, k-2, k-3
    T w1s[2], w0s[2];     // the last two multicast windows' starts (mc1w / mc0w; [0] the latest)
    double w1e[2] = {0, 0}, w0e[2] = {0, 0};  // their ends (numeric)
    int nw1 = 0, nw0 = 0;  // windows pushed (capped at 2)
    T se[5];               // segs: (last landing, pages), oldest first
    double sn[5] = {0, 0, 0, 0, 0};
    int nseg = 0;
    bool has_r1n = false, has_r0n = false, has_wd = false;
    double rd_busy0 = 0, exp0 = 0, exp1 = 0, A0 = 0, B0 = 0;
    // the components of the symbolic state (fixed order), and the last step's choices (for the period's consistency)
    template <class F>
    void each(F fn) {
        fn(risc1);
        fn(stream1);
        fn(r1n);
        fn(risc0);
        fn(stream0);
        fn(r0n);
        fn(wd);
        for (auto& x : ce) {
            fn(x);
        }
        for (auto& x : cs) {
            fn(x);
        }
        for (auto& x : w1s) {
            fn(x);
        }
        for (auto& x : w0s) {
            fn(x);
        }
        fn(se[0]);
        fn(se[1]);
        fn(se[2]);
    }
};

// a steady policy: -1 the state decides; 0 / 1 the branch forced (IN1_EARLY early, the in0 prefetch)
struct Force {
    int early = -1, pf = -1;
};

// one block's choices (branches and the values of the non-max-plus terms): a steady period repeats them
struct Choice1 {
    bool early = false, rw = false, prefetch = false;
    double m = 0, d1x = 0, d = 0, busy = 0;
    int nseg = 0;
    bool r0in = false, r0out = false;  // the block prefetched before it / the next one prefetched by it
    double xK = 0, xwl = 0;            // the cross term K min(1, wl / T) (RX_S: rx_s1 mc1 or rx_s0 mc0)
};

template <class T>
struct Seg0 {
    T done, t_end;
    double busy;
};
// simulate's seg0: one in0 read segment of n pages issued at t on the stream ending at stream
template <class T>
Seg0<T> seg0(const Blk& b, const T& t, double n, const T& stream, double tpg) {
    const T s0 = t + (b.din ? C::C_ISS0_BLK / b.fk : 0.0);
    const double tp = tpg != 0.0 ? tpg : b.tpg_;
    const T beg = mx(s0 + b.L0, stream);
    const T done = mx(beg + n * tp, s0 + n * b.iss0pg / b.fk + b.L0);
    const T t_end = mx(t + (C::C_ISS0_BLK + n * b.iss0pg) / b.fk, done - std::min(n, C::Q_RD) * tp);
    return {done, t_end, std::max(0.0, val(done) - val(beg))};
}

// simulate's loop body for block k (its JUMP aside): the same operations in the same order. mid: a steady middle block
// (past every slot's first gate, not the first block nor the last of an output block, more blocks follow)
template <class T>
void step(const Blk& b, St<T>& s, int64_t k, bool mid, Choice1& ch, const Force& fo = Force{}, double lamT = 0.0) {
    // lamT > 0 (a steady middle block): the period, for the terms that read the window period (PF4, RX_S)
    const bool per = mid && lamT > 0.0;
    ch.xK = 0.0;
    const T NG = cst<T>(NEG);
    const bool g1 = mid || k >= b.nslot1, g0 = mid || k >= b.nslot0, more = mid || k + 1 < b.nbt;
    // ---- in1 sender iteration k
    const T slot_free1 = g1 ? s.ce[b.nslot1 - 1] : NG;
    T t = mx(s.risc1, slot_free1);
    T r1k;
    if (!s.has_r1n) {
        s.stream1 = mx(t + b.L1, s.stream1) + b.rd1;
        r1k = s.stream1;
        t = t + b.iss1;
    } else {
        r1k = s.r1n;
    }
    s.has_r1n = false;
    bool early = false, rw = false;
    const bool gn1 = mid || k + 1 - b.nslot1 >= 0;
    if (b.nslot1 > 2 && more) {  // IN1_EARLY
        const T cn = gn1 ? s.ce[b.nslot1 - 2] : NG;
        if (mid && fo.early >= 0 ? fo.early == 1 : val(cn) <= val(t)) {
            early = true;
            s.stream1 = mx(s.stream1 + b.rd1, t + b.L1 + b.rd1_own);  // PF4
            s.r1n = s.stream1;
            s.has_r1n = true;
            t = t + b.iss1;
            t = mx(t, s.stream1 - b.q1 * b.rd1);  // IN1_PACED
            rw = true;
        }
    }
    t = mx(t, r1k);
    if (b.nslot1 > 2 && more && !early) {
        t = mx(t, gn1 ? s.ce[b.nslot1 - 2] : NG);
        s.stream1 = mx(s.stream1 + b.rd1, t + b.L1 + b.rd1_own);  // PF4 (as the early issue above)
        s.r1n = s.stream1;
        s.has_r1n = true;
        t = t + b.iss1;
        t = mx(t, s.stream1 - b.q1 * b.rd1);
        rw = true;
    }
    t = mx(t, slot_free1 + b.sem);
    const double slow1 = rw ? C::MC_RESP_SLOW : 1.0;
    double m = 0.0;
    if (b.resp1 && rw) {  // PF4
        const double d1 = b.mc1 * slow1;
        const double T_ = per ? lamT
                              : (s.nw1 >= 2 && val(s.w1s[0]) > val(s.w1s[1])) ? val(s.w1s[0]) - val(s.w1s[1])
                                                                              : b.iss1 + d1 + C::C_LOOP0 / b.fk;
        const double a_ = T_ > 1.25 * b.resp1 ? b.resp1 * d1 / (T_ - b.resp1) : b.resp1;
        m = a_;
        m = b.resp1 < m ? b.resp1 : m;
        m = b.ovP < m ? b.ovP : m;
        t = t + m;
        tag_m(t);
    }
    double d1x = 0.0;
    if (b.rx_s1 && s.nw0 >= 2 && val(s.w0s[0]) > val(s.w0s[1])) {
        const double wl = s.w0e[0] - val(s.w0s[0]);
        d1x = b.rx_s1 * std::min(1.0, wl / (per ? lamT : val(s.w0s[0]) - val(s.w0s[1]))) * b.mc1;
        ch.xK = b.rx_s1 * b.mc1;
        ch.xwl = wl;
    }
    s.w1s[1] = s.w1s[0];
    s.w1e[1] = s.w1e[0];
    s.w1s[0] = t;
    s.w1e[0] = val(t) + b.mc1 * slow1 + d1x;
    s.nw1 = std::min(2, s.nw1 + 1);
    t = t + (b.mc1 * slow1 + d1x);
    if (d1x > 0.0) {
        tag_x(t);
    }
    const T B = t + b.fl1;
    s.risc1 = b.tr ? t + C::C_LOOP0 / b.fk : t;  // PF2 (PF-1)
    // ---- in0 sender iteration k (IN0_CONC, one sender per row, kernel order)
    const T slot_free = g0 ? s.ce[b.nslot0 - 1] : NG;
    const T own_free = g0 ? s.cs[b.nslot0 - 1] : NG;  // IN0_OWNSLOT
    t = mx(s.risc0, own_free);
    const double npk = double(b.n0);
    const double busy0 = s.rd_busy0;
    auto push = [&](const T& e, double n) {
        s.se[s.nseg] = e;
        s.sn[s.nseg] = n;
        ++s.nseg;
    };
    T r0k;
    ch.r0in = s.has_r0n;
    if (!s.has_r0n) {
        const auto r = seg0(b, t, npk, s.stream0, (!mid && k < b.n0s) ? b.tpg_first : 0.0);
        s.stream0 = r.done;
        t = r.t_end;
        s.rd_busy0 += r.busy;
        r0k = r.done;
        push(r.done, npk);
    } else {
        r0k = s.r0n;
    }
    s.has_r0n = false;
    const int64_t kn = k + b.n0s;
    double own_nxt;
    if (mid) {
        own_nxt = b.nslot0 >= 2 ? val(s.cs[b.nslot0 - 2]) : INF;
    } else {
        const int64_t nxt = kn - b.nslot0;
        own_nxt = (0 <= nxt && nxt < k) ? val(s.cs[k - 1 - nxt]) : (nxt < 0 ? NEG : INF);
    }
    const bool prefetch = b.nslot0 > 2 && (mid || kn < b.nbt) && (mid && fo.pf >= 0 ? fo.pf == 1 : own_nxt <= val(t));
    const double nkn = prefetch ? double(b.n0) : 0.0;
    double npre = 0;
    if (prefetch) {
        npre = (b.din && 0 < C::IN0_PFCAP && C::IN0_PFCAP < nkn && nkn > C::IN0_PFMIN) ? double(C::IN0_PFCAP) : nkn;
        const auto r = seg0(b, t, npre, s.stream0, 0.0);
        s.stream0 = r.done;
        t = r.t_end;
        s.rd_busy0 += r.busy;
        s.r0n = r.done;
        s.has_r0n = true;
        push(r.done, npre);
    }
    t = mx(mx(t, r0k), slot_free + b.sem);
    double d = b.mc0;
    double pend = 0;
    for (int i = 0; i < s.nseg; ++i) {
        const double e_ = val(s.se[i]);
        if (e_ > val(t) + b.res) {
            pend += std::min(s.sn[i], (e_ - val(t) - b.res) / b.tpg0);
        }
    }
    if (pend > 0) {
        double dd = d - b.res;
        dd = pend * b.tpg0 <= dd + b.p_ * pend ? dd + b.p_ * pend : dd / (1.0 - std::min(0.9, b.p_ / b.tpg0));
        d = b.res + dd;
    }
    if (s.nseg > 2) {
        s.se[0] = s.se[s.nseg - 2];
        s.sn[0] = s.sn[s.nseg - 2];
        s.se[1] = s.se[s.nseg - 1];
        s.sn[1] = s.sn[s.nseg - 1];
        s.nseg = 2;
    }
    bool rx0 = false;
    if (b.rx_s0 && s.nw1 >= 2 && val(s.w1s[0]) > val(s.w1s[1])) {
        const double wl = s.w1e[0] - val(s.w1s[0]);
        const double ovf = std::min(1.0, wl / (per ? lamT : val(s.w1s[0]) - val(s.w1s[1])));
        d += b.rx_s0 * ovf * b.mc0;
        rx0 = ovf > 0.0;
        ch.xK = b.rx_s0 * b.mc0;
        ch.xwl = wl;
    }
    s.w0s[1] = s.w0s[0];
    s.w0e[1] = s.w0e[0];
    s.w0s[0] = t;
    s.w0e[0] = val(t) + d;
    s.nw0 = std::min(2, s.nw0 + 1);
    t = t + d;
    if (rx0) {
        tag_x(t);
    }
    const T A_own = t;
    const T A = t + b.fl0;
    double loop = C::C_LOOP0;
    if (prefetch && nkn > npre) {
        const auto r = seg0(b, t + C::PKT_CYC / b.fk, nkn - npre, s.stream0, 0.0);
        s.stream0 = r.done;
        t = r.t_end;
        s.rd_busy0 += r.busy;
        s.r0n = mx(s.r0n, r.done);
        push(r.done, nkn - npre);
        loop = std::max(0.0, loop - C::PKT_CYC);
    }
    t = t + loop / b.fk;
    s.risc0 = t;
    // ---- compute
    const bool k0 = mid || k > 0;
    const T prev = k0 ? s.ce[0] : cst<T>(0.0);
    T start = mx(mx(prev, A), B);
    if (k0 && val(start) > val(prev)) {
        if (val(A) >= val(B)) {
            s.exp0 += val(start) - val(prev);
        } else {
            s.exp1 += val(start) - val(prev);
        }
    }
    const bool lastk = !mid && k % b.nb == b.nb - 1;
    if (lastk && s.has_wd && b.nob > 1) {
        start = mx(start, s.wd - b.t_blk);
    }
    const double rl = lastk ? b.reload : 0.0;
    const T ce = start + b.t_blk + rl;
    const T cs = mx(mx(k0 ? s.cs[0] : cst<T>(0.0), A_own), B) + b.t_blk + rl;
    if (lastk && b.nob > 1 && k + 1 < b.nbt) {
        s.wd = ce - b.t_blk - b.reload + (b.t_blk + b.reload) / double(b.nsub) + double(b.nsub) * b.w;
        s.has_wd = true;
    }
    if (!mid && k == 0) {
        s.A0 = val(A);
        s.B0 = val(B);
    }
    s.ce[2] = s.ce[1];
    s.ce[1] = s.ce[0];
    s.ce[0] = ce;
    s.cs[2] = s.cs[1];
    s.cs[1] = s.cs[0];
    s.cs[0] = cs;
    ch.early = early;
    ch.rw = rw;
    ch.prefetch = prefetch;
    ch.m = m;
    ch.d1x = d1x;
    ch.d = d;
    ch.busy = s.rd_busy0 - busy0;
    ch.nseg = s.nseg;
    ch.r0out = s.has_r0n;
}


// ---- the steady period in closed form: the period matrix of one middle block (max-plus), its eigenvalue and vectors
using Mat = std::array<std::array<double, NS>, NS>;  // M[j][i]: x'_j = max_i (M[j][i] + x_i)
using Vec = std::array<double, NS>;

Vec comps(St<double>& x) {
    Vec a;
    int i = 0;
    x.each([&](double& c) { a[i++] = c; });
    return a;
}
void set_comps(St<double>& x, const Vec& a) {
    int i = 0;
    x.each([&](double& c) { c = a[i++]; });
}

// the symbolic step from the numeric state x (its choices taken at x): the matrix, and x stepped numerically
template <class S>
void copy_numeric(const S& from, St<TV>& to) {
    for (int j = 0; j < 2; ++j) {
        to.w1e[j] = from.w1e[j];
        to.w0e[j] = from.w0e[j];
    }
    to.nw1 = from.nw1;
    to.nw0 = from.nw0;
    for (int j = 0; j < 5; ++j) {
        to.sn[j] = from.sn[j];
    }
    to.nseg = from.nseg;
    to.has_r1n = from.has_r1n;
    to.has_r0n = from.has_r0n;
    to.has_wd = from.has_wd;
    to.rd_busy0 = from.rd_busy0;
    to.exp0 = from.exp0;
    to.exp1 = from.exp1;
    to.A0 = from.A0;
    to.B0 = from.B0;
}
using CMat = std::array<std::array<uint8_t, NS>, NS>;
void period_matrix(const Blk& b, St<double> x, Mat& M, St<double>& x1, Choice1& ch, const Force& fo, int p = 1,
                   double lamT = 0.0, CMat* CM = nullptr, CMat* CX = nullptr) {
    St<TV> s;
    copy_numeric(x, s);
    const Vec a = comps(x);
    int i = 0;
    s.each([&](TV& c) {
        c.v = a[i];
        c.w.fill(NEG);
        c.w[i] = 0.0;
        c.cm.fill(0);
        c.cx.fill(0);
        ++i;
    });
    for (int q = 0; q < p; ++q) {
        step(b, s, 0, true, ch, fo, lamT);
    }
    x1 = x;
    Vec a1;
    int j = 0;
    s.each([&](TV& c) {
        a1[j] = c.v;
        for (int q = 0; q < NS; ++q) {
            M[j][q] = c.w[q];
            if (CM) {
                (*CM)[j][q] = c.cm[q];
                (*CX)[j][q] = c.cx[q];
            }
        }
        ++j;
    });
    set_comps(x1, a1);
    for (int q = 0; q < 2; ++q) {
        x1.w1e[q] = s.w1e[q];
        x1.w0e[q] = s.w0e[q];
    }
    x1.nw1 = s.nw1;
    x1.nw0 = s.nw0;
    for (int q = 0; q < 5; ++q) {
        x1.sn[q] = s.sn[q];
    }
    x1.nseg = s.nseg;
    x1.has_r1n = s.has_r1n;
    x1.has_r0n = s.has_r0n;
    x1.has_wd = s.has_wd;
    x1.rd_busy0 = s.rd_busy0;
    x1.exp0 = s.exp0;
    x1.exp1 = s.exp1;
}

// a > b by more than rounding (b = -inf: any finite a)
inline bool gt(double a, double b) { return b == NEG ? a != NEG : a > b + 1e-12 * (1.0 + std::abs(b)); }

struct Spec {
    double lam = NEG;
    int c = -1, L = 0;  // a node of the critical cycle, the cycle's length (blocks)
    std::array<int, NS> pi;  // the final policy (each node's argmax predecessor): the critical cycle follows it from c
};
// Howard's policy iteration for the max cycle mean of M (Cochet-Terrasson, Cohen, Gaubert, McGettrick, Quadrat 1998):
// exact, finite; -> the eigenvalue and a critical cycle
Spec howard(const Mat& M) {
    std::array<int, NS> pi;
    Vec eta, v;
    v.fill(0.0);
    eta.fill(NEG);
    for (int j = 0; j < NS; ++j) {
        pi[j] = -1;
        double best = NEG;
        for (int i = 0; i < NS; ++i) {
            if (M[j][i] > best) {
                best = M[j][i];
                pi[j] = i;
            }
        }
    }
    Spec sp;
    std::array<bool, NS> had{};
    for (int it = 0; it < 64; ++it) {
        // value determination
        std::array<int, NS> mark;
        mark.fill(-1);
        Vec nv = v;
        sp = Spec{};
        for (int j0 = 0; j0 < NS; ++j0) {
            if (mark[j0] != -1) {
                continue;
            }
            std::array<int, NS> path;
            int np = 0, cur = j0;
            while (cur >= 0 && mark[cur] == -1) {
                mark[cur] = j0;
                path[np++] = cur;
                cur = pi[cur];
            }
            if (cur >= 0 && mark[cur] == j0) {  // a new cycle through cur
                double sum = 0.0;
                int len = 0, x = cur;
                std::array<int, NS> cyc;
                do {
                    cyc[len++] = x;
                    sum += M[x][pi[x]];
                    x = pi[x];
                } while (x != cur);
                const double e = sum / len;
                eta[cur] = e;
                nv[cur] = had[cur] ? v[cur] : 0.0;
                for (int q = len - 1; q >= 1; --q) {
                    const int y = cyc[q], z = cyc[(q + 1) % len];
                    eta[y] = e;
                    nv[y] = M[y][z] - e + nv[z];
                }
                for (int q = 0; q < len; ++q) {
                    mark[cyc[q]] = -2;
                }
                if (e > sp.lam) {
                    sp.lam = e;
                    sp.c = cur;
                    sp.L = len;
                }
            }
            for (int q = np - 1; q >= 0; --q) {
                const int y = path[q];
                if (mark[y] == -2) {
                    continue;
                }
                const int z = pi[y];
                if (z < 0 || eta[z] == NEG) {
                    eta[y] = NEG;
                    nv[y] = NEG;
                } else {
                    eta[y] = eta[z];
                    nv[y] = M[y][z] - eta[z] + nv[z];
                }
                mark[y] = -2;
            }
        }
        v = nv;
        for (int j = 0; j < NS; ++j) {
            had[j] = eta[j] != NEG;
        }
        // policy improvement: first the cycle means, then the values
        bool changed = false;
        for (int j = 0; j < NS; ++j) {
            if (pi[j] < 0) {
                continue;
            }
            int arg = pi[j];
            double best = eta[arg];
            for (int i = 0; i < NS; ++i) {
                if (M[j][i] != NEG && gt(eta[i], best)) {
                    best = eta[i];
                    arg = i;
                }
            }
            if (arg != pi[j]) {
                pi[j] = arg;
                changed = true;
            }
        }
        if (!changed) {
            for (int j = 0; j < NS; ++j) {
                if (pi[j] < 0 || eta[j] == NEG) {
                    continue;
                }
                int arg = pi[j];
                double best = M[j][arg] + v[arg];
                for (int i = 0; i < NS; ++i) {
                    if (M[j][i] != NEG && std::abs(eta[i] - eta[j]) <= 1e-12 * (1.0 + std::abs(eta[j]))) {
                        const double c = M[j][i] + v[i];
                        if (gt(c, best)) {
                            best = c;
                            arg = i;
                        }
                    }
                }
                if (arg != pi[j]) {
                    pi[j] = arg;
                    changed = true;
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    sp.pi = pi;
    return sp;
}

// longest paths of M - lam: h[i] from c to i, g[j] from j to c (no positive cycle: at most NS rounds)
void spectral(const Mat& M, double lam, int c, Vec& h, Vec& g) {
    h.fill(NEG);
    g.fill(NEG);
    h[c] = 0.0;
    g[c] = 0.0;
    for (int r = 0; r < NS + 1; ++r) {
        bool ch = false;
        for (int j = 0; j < NS; ++j) {
            for (int i = 0; i < NS; ++i) {
                if (M[j][i] == NEG) {
                    continue;
                }
                const double w = M[j][i] - lam;
                if (h[i] != NEG && gt(h[i] + w, h[j])) {
                    h[j] = h[i] + w;
                    ch = true;
                }
                if (g[j] != NEG && gt(g[j] + w, g[i])) {
                    g[i] = g[j] + w;
                    ch = true;
                }
            }
        }
        if (!ch) {
            break;
        }
    }
}

bool same_choice(const Choice1& a, const Choice1& b) {
    auto eq = [](double x, double y) { return std::abs(x - y) <= 1e-9 * (1.0 + std::abs(x)); };
    return a.early == b.early && a.rw == b.rw && a.prefetch == b.prefetch && a.nseg == b.nseg && a.r0in == b.r0in &&
           a.r0out == b.r0out && eq(a.m, b.m) &&
           eq(a.d1x, b.d1x) && eq(a.d, b.d);
}

// PSF step 5: how the closed form went (the check harness reads it)
struct SchedInfo {
    bool projected = false, consistent = false, mixed = false;
    int iters = 0, L = 0, period = 1;
    double lam = 0.0;
};

// ---- mechanisms 1 and 2: the period-dependent terms. In a steady period the window period is lam itself: PF4's
// m(lam) = min(r d1 / (lam - r) (lam > 1.25 r, else r), r, ovP) and the RX_S cross term x(lam) = K min(1, wl / lam).
// Both are non-increasing in lam, so the max cycle mean Lam(lam) of M(lam) is, and lam = Lam(lam) has one root: the
// largest of the cycles' own roots. A cycle's equation, L lam = W0 + n_m m(lam) + n_x x(lam), is on each piece of the
// two mins linear, quadratic or cubic in lam: its root in closed form.
double m_of(const Blk& b, double T) {
    const double r = b.resp1, d1 = b.mc1 * C::MC_RESP_SLOW;
    double m = T > 1.25 * r ? r * d1 / (T - r) : r;
    m = r < m ? r : m;
    return b.ovP < m ? b.ovP : m;
}
double x_of(double K, double wl, double T) { return K * std::min(1.0, wl / T); }

// the real roots of a3 x^3 + a2 x^2 + a1 x + a0 (a3 != 0), trigonometric / Cardano
std::vector<double> cubic_roots(double a3, double a2, double a1, double a0) {
    const double A = a2 / a3, B = a1 / a3, Cc = a0 / a3;
    const double Q = (3 * B - A * A) / 9, R = (9 * A * B - 27 * Cc - 2 * A * A * A) / 54, D = Q * Q * Q + R * R;
    std::vector<double> out;
    if (D > 0) {
        const double sq = std::sqrt(D);
        out.push_back(std::cbrt(R + sq) + std::cbrt(R - sq) - A / 3);
    } else {
        const double th = std::acos(std::max(-1.0, std::min(1.0, R / std::sqrt(-Q * Q * Q))));
        for (int k = 0; k < 3; ++k) {
            out.push_back(2 * std::sqrt(-Q) * std::cos((th + 2 * M_PI * k) / 3) - A / 3);
        }
    }
    return out;
}

// the root of L lam = W0 + nm m(lam) + nx x(lam) (decreasing in lam)
double cycle_root(const Blk& b, double L, double W0, int nm, int nx, double K, double wl) {
    auto f = [&](double l) { return W0 + nm * m_of(b, l) + nx * x_of(K, wl, l) - L * l; };
    const double r = b.resp1, cap = std::min(r, b.ovP);
    std::vector<double> bp{0.0};
    if (nm && r > 0) {
        bp.push_back(1.25 * r);
        if (cap > 0) {
            bp.push_back(r + r * b.mc1 * C::MC_RESP_SLOW / cap);
        }
    }
    if (nx && wl > 0) {
        bp.push_back(wl);
    }
    std::sort(bp.begin(), bp.end());
    bp.push_back(INF);
    for (size_t q = 0; q + 1 < bp.size(); ++q) {
        const double lo = bp[q], hi = bp[q + 1];
        if (hi != INF && f(hi) > 0) {
            continue;  // the root lies above this piece
        }
        if (lo > 0 && f(lo * (1 + 1e-15) + 1e-300) <= 0) {
            return lo;  // f jumps across 0 at lo (m's step at 1.25 r)
        }
        // the piece's form: L l = Cc + Am / (l - r) + Bx / l
        const double mid = hi == INF ? 2 * lo + 1.0 : 0.5 * (lo + hi);
        double Cc = W0, Am = 0, Bx = 0;
        if (nm) {
            const double d1 = b.mc1 * C::MC_RESP_SLOW;
            const bool rat = mid > 1.25 * r && r * d1 / (mid - r) < cap;
            if (rat) {
                Am = nm * r * d1;
            } else {
                Cc += nm * m_of(b, mid);
            }
        }
        if (nx) {
            if (wl < mid) {
                Bx = nx * K * wl;
            } else {
                Cc += nx * K;
            }
        }
        std::vector<double> cand;
        if (Am == 0 && Bx == 0) {
            cand.push_back(Cc / L);
        } else if (Am == 0) {
            cand.push_back((Cc + std::sqrt(Cc * Cc + 4 * L * Bx)) / (2 * L));
        } else if (Bx == 0) {
            const double bb = L * r + Cc, cc = Cc * r - Am;
            cand.push_back((bb + std::sqrt(std::max(0.0, bb * bb - 4 * L * cc))) / (2 * L));
        } else {
            cand = cubic_roots(L, -(L * r + Cc), Cc * r - Am - Bx, Bx * r);
        }
        double best = NEG;
        for (double c : cand) {
            if (c >= lo * (1 - 1e-12) && (hi == INF || c <= hi * (1 + 1e-12))) {
                best = std::max(best, c);
            }
        }
        if (best != NEG) {
            return std::max(lo, hi == INF ? best : std::min(hi, best));
        }
        return hi == INF ? lo : hi;  // (rounding at a piece's end)
    }
    return 0.0;
}

// the steady period with its period-dependent terms: from Lam(inf) (a lower bound) up through the critical cycles' own
// roots (each <= lam*, finite) -> lam*, its matrix and Howard's spectrum
Spec lam_fixed(const Blk& b, const St<double>& x, const Force& fo, int p, Mat& M, St<double>& x1, Choice1& ch) {
    CMat CM, CX;
    double lam = 1e30;
    period_matrix(b, x, M, x1, ch, fo, p, lam, &CM, &CX);
    Spec sp = howard(M);
    const bool dep = b.resp1 > 0 || b.rx_s0 > 0 || b.rx_s1 > 0;
    if (!dep) {
        return sp;
    }
    lam = sp.lam / p;
    for (int it = 0; it < 12; ++it) {
        period_matrix(b, x, M, x1, ch, fo, p, lam, &CM, &CX);
        sp = howard(M);
        if (sp.lam / p <= lam * (1 + 1e-12)) {
            break;
        }
        // the critical cycle's equation
        double Wc = 0;
        int nm = 0, nx = 0, len = 0;
        int y = sp.c;
        do {
            const int z = sp.pi[y];
            Wc += M[y][z];
            nm += CM[y][z];
            nx += CX[y][z];
            ++len;
            y = z;
        } while (y != sp.c && len <= NS);
        const double W0 = Wc - nm * m_of(b, lam) - nx * x_of(ch.xK, ch.xwl, lam);
        const double nl = cycle_root(b, double(len * p), W0, nm, nx, ch.xK, ch.xwl);
        lam = std::max(lam * (1 + 1e-12), nl);
    }
    period_matrix(b, x, M, x1, ch, fo, p, lam, &CM, &CX);
    sp = howard(M);
    return sp;
}

// max-plus matrix product (C = A after B: x'' = A (B x))
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C;
    for (int j = 0; j < NS; ++j) {
        for (int i = 0; i < NS; ++i) {
            double v = NEG;
            for (int q = 0; q < NS; ++q) {
                if (A[j][q] != NEG && B[q][i] != NEG) {
                    v = std::max(v, A[j][q] + B[q][i]);
                }
            }
            C[j][i] = v;
        }
    }
    return C;
}

// one projection: the period matrix M taken at state x under policy fo; x0 (after the fill) moved n steady blocks.
// M's critical cycle of length L: B = M^L has cyclicity 1 on it, so B^q -> q L lam + max over the cycle's nodes c of
// h_c g_c^T (the longest paths of B - L lam from / to c); the n mod L blocks left by the period's own equations.
St<double> proj_once(const Blk& b, const St<double>& x0, const St<double>& x, int64_t n, const Force& fo, double& lam,
                     int& L, Choice1& ch, int p = 1) {
    Mat M;
    St<double> x1;
    Spec sp = lam_fixed(b, x, fo, p, M, x1, ch);
    sp.lam /= double(p);  // per block
    lam = sp.lam;
    L = std::max(1, sp.L) * p;  // blocks per period of the projection
    const Vec a0 = comps(const_cast<St<double>&>(x0));
    std::vector<int> crit{sp.c};
    Mat Bm = M;
    if (L > p) {
        for (int q = 1; q < L / p; ++q) {
            Bm = mat_mul(Bm, M);
        }
        // the cycle's other nodes (Howard's policy cycle through sp.c: follow the argmax predecessors of M at lam)
        crit.clear();
        Vec h, g;
        spectral(M, sp.lam * double(p), sp.c, h, g);
        for (int i = 0; i < NS; ++i) {
            if (h[i] != NEG && g[i] != NEG && std::abs(h[i] + g[i]) <= 1e-9 * (1.0 + std::abs(h[i]))) {
                crit.push_back(i);  // on a critical cycle through c
            }
        }
    }
    const int64_t nq = n / L, nr = n % L;
    Vec an;
    an.fill(NEG);
    for (const int c : crit) {
        Vec h, g;
        spectral(Bm, double(L) * sp.lam, c, h, g);
        double alpha = NEG;
        for (int j = 0; j < NS; ++j) {
            if (g[j] != NEG && a0[j] != NEG) {
                alpha = std::max(alpha, a0[j] + g[j]);
            }
        }
        for (int i = 0; i < NS; ++i) {
            if (h[i] != NEG && alpha != NEG) {
                an[i] = std::max(an[i], alpha + h[i] + double(nq * L) * sp.lam);
            }
        }
    }
    St<double> xn = x1;  // the steady choices' structure (flags, pages, window lengths)
    const Vec c1 = comps(x1);
    set_comps(xn, an);
    for (int q = 0; q < 2; ++q) {
        xn.w1e[q] = an[13 + q] + (x1.w1e[q] - c1[13 + q]);
        xn.w0e[q] = an[15 + q] + (x1.w0e[q] - c1[15 + q]);
    }
    const double db = (x1.rd_busy0 - x.rd_busy0) / p, e0 = (x1.exp0 - x.exp0) / p, e1 = (x1.exp1 - x.exp1) / p;
    xn.rd_busy0 = x0.rd_busy0 + double(nq * L) * db;
    xn.exp0 = x0.exp0 + double(nq * L) * e0;
    xn.exp1 = x0.exp1 + double(nq * L) * e1;
    xn.A0 = x0.A0;
    xn.B0 = x0.B0;
    Choice1 c2;
    for (int64_t r = 0; r < nr; ++r) {
        step(b, xn, 0, true, c2, fo, sp.lam);
    }
    return xn;
}

// the state after block k0 + n (n steady middle blocks after block k0, whose state is x0). First the period taken at
// the steady state's own choices (consistent: a steady step at the projected state makes the same choices and keeps
// the structure). A sender whose choice keeps flipping is slot-regulated (it prefetches / issues early whenever its
// slot is free): when it is the bottleneck its slots are always free, so its period is the always-policy's; when it is
// not, the others set the period and it keeps pace by mixing the two choices. Either way the period is the one under
// its always-policy (info.mixed: its own schedule then mixes).
St<double> project(const Blk& b, const St<double>& x0, int64_t n, SchedInfo& info, double& lam) {
    St<double> x = x0, xn;
    Force fo;
    for (int it = 0; it < 6; ++it) {
        info.iters = it + 1;
        Choice1 ch, ch2;
        xn = proj_once(b, x0, x, n, fo, lam, info.L, ch);
        St<double> y = xn;
        step(b, y, 0, true, ch2, Force{}, lam);
        const bool cons = same_choice(ch, ch2) && ch.r0in == ch.r0out;
        if (cons && (fo.early < 0 && fo.pf < 0)) {
            info.consistent = true;
            return xn;
        }
        if (fo.early >= 0 || fo.pf >= 0) {
            if (it >= 3) {
                info.consistent = cons;
                info.mixed = !cons;
                return xn;
            }
        } else if (it >= 2) {  // the free policy does not settle: force the flipping sender(s)
            if (b.nslot1 > 2 && (ch.early != ch2.early)) {
                fo.early = 1;
            }
            if (b.nslot0 > 2 && (ch.prefetch != ch2.prefetch || ch.r0in != ch.r0out || ch.r0in != ch2.r0in)) {
                fo.pf = 1;
            }
            if (fo.early < 0 && fo.pf < 0) {  // flips in the non-max-plus terms only
                info.mixed = true;
                return xn;
            }
            xn.has_r0n = fo.pf == 1 ? true : xn.has_r0n;
        }
        x = xn;
    }
    return xn;
}
#endif  // AMM_2D_SCHED
}  // namespace

// The block-by-block max-plus recursion (the in0 / in1 sender iterations, compute, the writer, the steady-state jump):
// the 2D price before P6. Reached only from estimate() under debug hook 2D_SIM=1 (an offline analysis tool, DESIGN
// §2.37); its terms are the same blk_consts as the closed form's. Unlike the closed form it models the in0 prefetch
// skip of the pre-IN0_PFWAIT kernel (own_nxt <= t), DESIGN §2.36-§2.37.
std::pair<double, Terms> simulate(
    uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, uint32_t w_tb, const std::string& fid, const Cfg& cfg, Io io, double f,
    const std::string& dtype_in, double rho, double act_cyc) {
    const Blk bk = blk_consts(Mt_, Kt_, Nt_, w_tb, fid, cfg, io, f, dtype_in, rho);
    const int64_t Mt = bk.Mt, Kt = bk.Kt, Nt = bk.Nt, pcm = bk.pcm, pcn = bk.pcn, sh = bk.sh, sw = bk.sw;
    const int64_t nobm = bk.nobm, nobw = bk.nobw, nob = bk.nob, nbx = bk.nbx, nby = bk.nby, cores = bk.cores, nb = bk.nb;
    const int64_t nslot1 = bk.nslot1, nslot0 = bk.nslot0, n0 = bk.n0, n0s = bk.n0s, nbt = bk.nbt;
    const bool din = bk.din, dout = bk.dout, tr = bk.tr;
    const std::string& dtype = bk.dtype;
    const double fk = bk.fk, atb = bk.atb, tpg0 = bk.tpg0, tpg_first = bk.tpg_first, tpg_ = bk.tpg_, L0 = bk.L0;
    const double L1 = bk.L1, rd1 = bk.rd1, rd1_own = bk.rd1_own, q1 = bk.q1, iss1 = bk.iss1, mc1 = bk.mc1, fl1 = bk.fl1;
    const double sem = bk.sem, resp1 = bk.resp1, ovP = bk.ovP, rx_s0 = bk.rx_s0, rx_s1 = bk.rx_s1, cyc = bk.cyc;
    const double t_blk = bk.t_blk, rl_cyc = bk.rl_cyc, reload = bk.reload, tiles = bk.tiles, osc = bk.osc, w = bk.w;
    const double out_door = bk.out_door, iss0pg = bk.iss0pg;
    const int64_t nsub = bk.nsub;
    const std::vector<double> h0{bk.h0}, mc0v{bk.mc0}, fl0v{bk.fl0};
    std::vector<double> wdone;
    std::vector<double> C_end(nbt, 0.0), Cs_end(nbt, 0.0);

    auto seg0 = [&](double t, double n, double stream, std::optional<double> tpg) {
        const double s0 = t + (din ? C::C_ISS0_BLK / fk : 0.0);
        const double tp = tpg.has_value() && *tpg != 0.0 ? *tpg : tpg_;
        const double done = std::max(std::max(s0 + L0, stream) + n * tp, s0 + n * iss0pg / fk + L0);
        const double t_end = std::max(t + (C::C_ISS0_BLK + n * iss0pg) / fk, done - std::min(n, C::Q_RD) * tp);
        return std::array<double, 4>{done, t_end, std::max(0.0, done - std::max(s0 + L0, stream)), done};
    };

    std::vector<std::pair<double, double>> segs;  // (last landing, pages) of the sender's recent read segments
    double risc1 = 0, stream1 = 0, rd_busy0 = 0;
    std::vector<std::pair<double, double>> mc1w, mc0w;
    double risc0v = 0, stream0v = 0;
    std::map<int64_t, double> rd_end0, rd_end1;
    double exp0 = 0, exp1 = 0;
    double A0 = 0, B0_ = 0;
    std::optional<std::vector<double>> prev_vec, prev_d;
    std::array<bool, 2> prev_flags{};
    int64_t k = 0;
    const double inf = INF;
    while (k < nbt) {
        // ---- in1 sender iteration k
        const double slot_free1 = k >= nslot1 ? C_end[k - nslot1] : NEG;
        double t = risc1 > slot_free1 ? risc1 : slot_free1;
        if (!rd_end1.contains(k)) {
            stream1 = rd_end1[k] = std::max(t + L1, stream1) + rd1;
            t += iss1;
        }
        double slow1 = 1.0;
        std::optional<std::pair<double, double>> rw;
        bool early = false;
        if (nslot1 > 2 && k + 1 < nbt && !rd_end1.contains(k + 1)) {  // IN1_EARLY
            const int64_t nxt = k + 1 - nslot1;
            if ((nxt >= 0 ? C_end[nxt] : NEG) <= t) {
                early = true;
                stream1 = rd_end1[k + 1] = std::max(stream1 + rd1, t + L1 + rd1_own);  // PF4
                const double rs1 = stream1 - rd1;
                rw = std::make_pair(rs1, stream1);
                t += iss1;
                t = std::max(t, stream1 - q1 * rd1);  // IN1_PACED
                slow1 = C::MC_RESP_SLOW;
            }
        }
        t = std::max(t, rd_end1.at(k));
        if (nslot1 > 2 && k + 1 < nbt && !early) {
            const int64_t nxt = k + 1 - nslot1;
            t = std::max(t, nxt >= 0 ? C_end[nxt] : NEG);
            stream1 = rd_end1[k + 1] = std::max(stream1 + rd1, t + L1 + rd1_own);  // PF4 (as the early issue above)
            const double rs1 = stream1 - rd1;
            rw = std::make_pair(rs1, stream1);
            t += iss1;
            t = std::max(t, stream1 - q1 * rd1);
            slow1 = C::MC_RESP_SLOW;
        }
        t = std::max(t, slot_free1 + sem);
        if (resp1 && rw.has_value()) {
            // PF4: the next-block responses arrive spread over the sender's period T: x = ovL d / (T - ovL), at most
            // every overlapping byte (ovL) and one response packet per router per multicast packet (ovP)
            const double d1 = mc1 * slow1;
            const double T_ = (mc1w.size() >= 2 && mc1w.back().first > mc1w[mc1w.size() - 2].first)
                                  ? mc1w.back().first - mc1w[mc1w.size() - 2].first
                                  : iss1 + d1 + C::C_LOOP0 / fk;
            const double a_ = T_ > 1.25 * resp1 ? resp1 * d1 / (T_ - resp1) : resp1;
            double m = a_;
            m = resp1 < m ? resp1 : m;
            m = ovP < m ? ovP : m;
            t += m;
        }
        double d1x = 0.0;
        if (rx_s1 && mc0w.size() >= 2 && mc0w.back().first > mc0w[mc0w.size() - 2].first) {
            d1x = rx_s1 *
                  std::min(1.0, (mc0w.back().second - mc0w.back().first) / (mc0w.back().first - mc0w[mc0w.size() - 2].first)) *
                  mc1;
        }
        mc1w.emplace_back(t, t + mc1 * slow1 + d1x);
        t += mc1 * slow1 + d1x;
        const double B = t + fl1;
        risc1 = t;
        if (tr) {  // PF2 (PF-1): the transposed in1 sender's own RISC loop outside its strip reads and its multicast
            risc1 += C::C_LOOP0 / fk;
        }
        // ---- in0 sender iteration k (IN0_CONC, one sender per row, kernel order)
        const double slot_free = k >= nslot0 ? C_end[k - nslot0] : NEG;
        const double own_free = k >= nslot0 ? Cs_end[k - nslot0] : NEG;  // IN0_OWNSLOT
        double risc0 = risc0v, stream0 = stream0v;
        t = risc0 > own_free ? risc0 : own_free;
        const double npk = double(n0);
        if (!rd_end0.contains(k)) {
            const auto r = seg0(t, npk, stream0, k < n0s ? std::optional<double>(tpg_first) : std::nullopt);
            stream0 = r[0];
            t = r[1];
            rd_busy0 += r[2];
            rd_end0[k] = stream0;
            segs.emplace_back(r[3], npk);
        }
        const int64_t kn = k + n0s;
        const int64_t nxt = kn - nslot0;
        const double own_nxt = (0 <= nxt && nxt < k) ? Cs_end[nxt] : (nxt < 0 ? NEG : inf);
        const bool prefetch = nslot0 > 2 && kn < nbt && !rd_end0.contains(kn) && own_nxt <= t;
        const double nkn = prefetch ? double(n0) : 0.0;
        double npre = 0;
        if (prefetch) {
            npre = (din && 0 < C::IN0_PFCAP && C::IN0_PFCAP < nkn && nkn > C::IN0_PFMIN) ? double(C::IN0_PFCAP) : nkn;
            const auto r = seg0(t, npre, stream0, std::nullopt);
            stream0 = r[0];
            t = r[1];
            rd_busy0 += r[2];
            rd_end0[kn] = r[3];
            segs.emplace_back(r[3], npre);
        }
        t = std::max({t, rd_end0.at(k), slot_free + sem});
        double d = mc0v[0];
        const double res = nbx > 1 ? std::min(d, (C::MC_PR_CYC() + C::MC_PR_HOP * h0[0]) / fk) : 0.0;
        double pend = 0;
        for (const auto& [e_, n_] : segs) {
            if (e_ > t + res) {
                pend += std::min(n_, (e_ - t - res) / tpg0);
            }
        }
        if (pend > 0) {
            const double p_ = double(noc::flits(atb)) / fk;  // MC_RESP_PG: the page's flits on the row links
            double dd = d - res;
            dd = pend * tpg0 <= dd + p_ * pend ? dd + p_ * pend : dd / (1.0 - std::min(0.9, p_ / tpg0));
            d = res + dd;
        }
        if (segs.size() > 2) {
            segs.erase(segs.begin(), segs.end() - 2);
        }
        if (rx_s0 && mc1w.size() >= 2 && mc1w.back().first > mc1w[mc1w.size() - 2].first) {
            const double ovf = std::min(
                1.0, (mc1w.back().second - mc1w.back().first) / (mc1w.back().first - mc1w[mc1w.size() - 2].first));
            d += rx_s0 * ovf * mc0v[0];
        }
        mc0w.emplace_back(t, t + d);
        t += d;
        const double A_own = t;
        const double A = t + fl0v[0];
        double loop = C::C_LOOP0;
        if (prefetch && nkn > npre) {
            const auto r = seg0(t + C::PKT_CYC / fk, nkn - npre, stream0, std::nullopt);
            stream0 = r[0];
            t = r[1];
            rd_busy0 += r[2];
            auto it = rd_end0.find(kn);
            rd_end0[kn] = std::max(it != rd_end0.end() ? it->second : r[3], r[3]);
            segs.emplace_back(r[3], nkn - npre);
            loop = std::max(0.0, loop - C::PKT_CYC);
        }
        t += loop / fk;
        risc0v = t;
        stream0v = stream0;
        // ---- compute
        const double prev = k > 0 ? C_end[k - 1] : 0.0;
        double start = std::max({prev, A, B});
        if (k > 0 && start > prev) {
            if (A >= B) {
                exp0 += start - prev;
            } else {
                exp1 += start - prev;
            }
        }
        const bool lastk = k % nb == nb - 1;
        if (lastk && !wdone.empty() && nob > 1) {
            start = std::max(start, wdone.back() - t_blk);
        }
        C_end[k] = start + t_blk + (lastk ? reload : 0.0);
        Cs_end[k] = std::max({k > 0 ? Cs_end[k - 1] : 0.0, A_own, B}) + t_blk + (lastk ? reload : 0.0);
        if (lastk && nob > 1 && k + 1 < nbt) {
            wdone.push_back(C_end[k] - t_blk - reload + (t_blk + reload) / double(nsub) + double(nsub) * w);
        }
        if (k == 0) {
            A0 = A;
            B0_ = B;
        }
        const int64_t ob0 = k - k % nb;
        if (JUMP && n0s == 1 && std::max<int64_t>(4, 3) <= k - ob0 && k < ob0 + nb - 4) {
            auto i0 = rd_end0.find(k + 1);
            auto i1 = rd_end1.find(k + 1);
            const bool n0none = i0 == rd_end0.end(), n1none = i1 == rd_end1.end();
            const double n0n = n0none ? 0.0 : i0->second, n1n = n1none ? 0.0 : i1->second;
            // vec without the two flags: risc0, stream0, risc1, stream1, C_end k..k-2, n0n, n1n, rd_busy0, exp0, exp1,
            // Cs_end k..k-2
            const std::vector<double> vec{risc0v, stream0v, risc1, stream1, C_end[k], C_end[k - 1], C_end[k - 2], n0n,
                                          n1n, rd_busy0, exp0, exp1, Cs_end[k], Cs_end[k - 1], Cs_end[k - 2]};
            const std::array<bool, 2> flags{n0none, n1none};
            if (prev_vec.has_value() && flags == prev_flags) {
                std::vector<double> dv(vec.size());
                for (size_t i = 0; i < vec.size(); ++i) {
                    dv[i] = vec[i] - (*prev_vec)[i];
                }
                const double dt = dv[4];
                const double tol = 1e-9 * std::max(1.0, std::abs(C_end[k]));
                bool same = true;
                for (size_t i = 0; i < dv.size(); ++i) {
                    if ((i < 9 || i >= 12) && !(i == 7 && n0none) && !(i == 8 && n1none)) {
                        same = same && std::abs(dv[i] - dt) <= tol;
                    }
                }
                bool same_d = false;
                if (same && prev_d.has_value()) {
                    same_d = true;
                    for (size_t i = 0; i < dv.size(); ++i) {
                        same_d = same_d && std::abs(dv[i] - (*prev_d)[i]) <= tol;
                    }
                }
                if (same_d) {
                    const int64_t m = ob0 + nb - 3 - k;
                    for (int64_t j = 1; j <= m; ++j) {
                        C_end[k + j] = C_end[k] + double(j) * dt;
                        Cs_end[k + j] = Cs_end[k] + double(j) * dt;
                    }
                    const double sh_ = double(m) * dt;
                    risc0v += sh_;
                    stream0v += sh_;
                    for (auto& [e_, n_] : segs) {
                        e_ += sh_;
                    }
                    risc1 += sh_;
                    stream1 += sh_;
                    rd_busy0 += double(m) * dv[9];
                    exp0 += double(m) * dv[10];
                    exp1 += double(m) * dv[11];
                    if (!n0none) {
                        rd_end0[k + 1 + m] = n0n + sh_;
                    }
                    if (!n1none) {
                        rd_end1[k + 1 + m] = n1n + sh_;
                    }
                    k += m + 1;
                    prev_vec.reset();
                    prev_d.reset();
                    continue;
                }
                if (same) {
                    prev_d = dv;
                } else {
                    prev_d.reset();
                }
            }
            prev_vec = vec;
            prev_flags = flags;
        }
        k += 1;
    }
    const double t_first = std::max(A0, B0_);
    const double last_start = C_end.back() - t_blk - reload;
    // NAT12: a math-thread epilogue (hw::act_cyc_arg < 0) holds the math thread per final subblock (per_sub)
    const double per_sub = (t_blk + reload) / double(nsub) + tiles * hw::act_math_part(act_cyc) / fk;
    const double b_rdy = cfg.bias ? risc1 + bk.bias_lat : -std::numeric_limits<double>::infinity();  // PLN2 (PLN-2)
    double wr = std::max({risc1, b_rdy, last_start});
    const double p_act = tiles * hw::act_pack_part(act_cyc) / fk;
    const double p_bias = (cfg.bias ? bias_sub_cycles(tiles) / fk : 0.0) + bk.tern_cyc / fk;  // (+ GCL5's pass)
    double avail = last_start;
    for (int64_t j = 0; j < nsub; ++j) {
        avail = std::max({avail, last_start + double(j + 1) * per_sub, j == 0 ? b_rdy : avail}) + p_act + p_bias;
        wr = std::max(wr, avail) + w;
    }
    double span = std::max({wr, C_end.back(), avail});
    if (out_door > 0.0) {  // ISR-7: the busiest door or link paces the writes (out_write_cycles, ISR-7d)
        span = std::max(span, last_start + per_sub + p_act + out_door);
    }
    span += bk.fence;  // KRN: the posted writes' fence after the last page
    const double rho_new = std::min(1.0, rd_busy0 / std::max(1e-9, stream0v));
    double busy = double(nob) * kernel_busy(dtype, fid, sh, sw, pcm, pcn, Kt, nb, cyc, rl_cyc, cores, atb, cfg.th, cfg.tw);
    const double A_bytes = double(nobw * Mt * Kt) * atb, W_bytes = double(nobm * Kt * Nt * w_tb);
    const double O_bytes = double(Mt * Nt * 2048) * osc;
    const double dram_bytes = W_bytes + (din ? A_bytes : 0.0) + (dout ? O_bytes : 0.0) + bk.tern_bytes;  // (GCL5)
    const double noc_bytes = (nbx > 1 ? A_bytes : 0.0) + (nby > 1 ? W_bytes : 0.0) + (din ? 0.0 : A_bytes) +
                             (dout ? 0.0 : O_bytes);
    busy += clk::k_dram_b() * dram_bytes + clk::k_noc_b() * noc_bytes + out_wreq_busy(bk);
    std::vector<double> mid;
    for (int64_t j = 2; j < nb - 1; ++j) {
        mid.push_back(C_end[j] - C_end[j - 1]);
    }
    std::sort(mid.begin(), mid.end());
    Terms tm;
    tm.f = f;
    tm.cores = cores;
    tm.nb = nb;
    tm.nslot0 = nslot0;
    tm.nslot1 = nslot1;
    tm.rho = rho_new;
    tm.fill = t_first;
    tm.period = mid.empty() ? 0.0 : mid[mid.size() / 2];
    tm.compute = double(nbt) * t_blk;
    tm.nob = nob;
    tm.exp_in0 = exp0;
    tm.exp_in1 = exp1;
    tm.out_tail = span - C_end.back();
    tm.busy = busy;
    return {span, tm};
}

#if AMM_2D_SCHED
namespace {
// PSF step 5 (DESIGN.md 2.36): simulate's schedule in closed form at (f, rho). The fill (blocks 0 .. max(nslot0,
// nslot1): every slot's first gate) and the last block from their explicit equations (step), the middle blocks from the
// period matrix's spectral projection (project), the writer loop in closed form. all_blocks: every block by its
// equations (the check of step against simulate).
std::pair<double, Terms> sched(
    uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, uint32_t w_tb, const std::string& fid, const Cfg& cfg, const Io& io, double f,
    const std::string& dtype_in, double rho, double act_cyc, SchedInfo* info, bool all_blocks) {
    const Blk b = blk_consts(Mt_, Kt_, Nt_, w_tb, fid, cfg, io, f, dtype_in, rho);
    St<double> s;
    {
        Vec z;
        z.fill(0.0);
        set_comps(s, z);
    }
    Choice1 ch;
    SchedInfo inf;
    const int64_t last = b.nbt - 1;
    const int64_t k0 = std::max(b.nslot0, b.nslot1);
    double lam = 0.0;
    std::vector<double> ce_k;
    if (all_blocks || b.nob > 1 || last <= k0 + 1) {
        for (int64_t k = 0; k <= last; ++k) {
            step(b, s, k, false, ch);
            ce_k.push_back(s.ce[0]);
        }
    } else {
        for (int64_t k = 0; k <= k0; ++k) {
            step(b, s, k, false, ch);
        }
        s = project(b, s, last - 1 - k0, inf, lam);
        inf.projected = true;
        inf.lam = lam;
        step(b, s, last, false, ch);
    }
    if (info) {
        *info = inf;
    }
    // ---- the tail: the writer loop over the last block's subblocks in closed form (avail_j and wr_j are maxima of
    // lines in j: their largest at j = 0 or nsub - 1)
    const double ce_last = s.ce[0];
    const double t_first = std::max(s.A0, s.B0);
    const double last_start = ce_last - b.t_blk - b.reload;
    // NAT12: a math-thread epilogue (hw::act_cyc_arg < 0) holds the math thread per final subblock (per_sub)
    const double per_sub = (b.t_blk + b.reload) / double(b.nsub) + b.tiles * hw::act_math_part(act_cyc) / b.fk;
    const double p_act = b.tiles * hw::act_pack_part(act_cyc) / b.fk;
    const double p_bias = cfg.bias ? bias_sub_cycles(b.tiles) / b.fk : 0.0;  // NAT: each subblock's bias pass
    const double pa = p_act + p_bias, ns = double(b.nsub);
    // PLN2 (PLN-2): the bias tiles reach the receivers bias_lat after the in1 sender's last block (s.risc1)
    const double b_rdy = cfg.bias ? s.risc1 + b.bias_lat : -std::numeric_limits<double>::infinity();
    auto avail = [&](double j) {
        return std::max(last_start + std::max(per_sub + (j + 1) * pa, (j + 1) * per_sub + pa), b_rdy + (j + 1) * pa);
    };
    const double wr =
        std::max({std::max({s.risc1, b_rdy, last_start}) + ns * b.w, avail(0) + ns * b.w, avail(ns - 1) + b.w});
    double span = std::max({wr, ce_last, avail(ns - 1)});
    if (b.out_door > 0.0) {  // ISR-7: the busiest door or link paces the writes (out_write_cycles, ISR-7d)
        span = std::max(span, last_start + per_sub + p_act + b.out_door);
    }
    span += b.fence;  // KRN: the posted writes' fence after the last page
    const double rho_new = std::min(1.0, s.rd_busy0 / std::max(1e-9, s.stream0));
    double busy = double(b.nob) * kernel_busy(b.dtype, fid, b.sh, b.sw, b.pcm, b.pcn, b.Kt, b.nb, b.cyc, b.rl_cyc, b.cores, b.atb, cfg.th, b.tw);
    const double A_bytes = double(b.nobw * b.Mt * b.Kt) * b.atb, W_bytes = double(b.nobm * b.Kt * b.Nt * w_tb);
    const double O_bytes = double(b.Mt * b.Nt * 2048) * b.osc;
    const double dram_bytes = W_bytes + (b.din ? A_bytes : 0.0) + (b.dout ? O_bytes : 0.0);
    const double noc_bytes = (b.nbx > 1 ? A_bytes : 0.0) + (b.nby > 1 ? W_bytes : 0.0) + (b.din ? 0.0 : A_bytes) +
                             (b.dout ? 0.0 : O_bytes);
    busy += clk::k_dram_b() * dram_bytes + clk::k_noc_b() * noc_bytes + out_wreq_busy(b);
    Terms tm;
    tm.f = f;
    tm.cores = b.cores;
    tm.nb = b.nb;
    tm.nslot0 = b.nslot0;
    tm.nslot1 = b.nslot1;
    tm.rho = rho_new;
    tm.fill = t_first;
    if (inf.projected) {
        tm.period = lam;
    } else {
        std::vector<double> mid;
        for (int64_t j = 2; j < b.nb - 1 && j < int64_t(ce_k.size()); ++j) {
            mid.push_back(ce_k[j] - ce_k[j - 1]);
        }
        std::sort(mid.begin(), mid.end());
        tm.period = mid.empty() ? 0.0 : mid[mid.size() / 2];
    }
    tm.compute = double(b.nbt) * b.t_blk;
    tm.nob = b.nob;
    tm.exp_in0 = s.exp0;
    tm.exp_in1 = s.exp1;
    tm.out_tail = span - ce_last;
    tm.busy = busy;
    return {span, tm};
}
}  // namespace
#endif  // AMM_2D_SCHED

namespace {
// P6 (DESIGN.md 2.37): the 2D block pipeline's price as a handful of closed formulas, no stepping. The program is a
// set of loops that run once per K block: the in0 sender (its reads, its multicast), the in1 sender (its reads, its
// multicast), compute, and the CB slots that tie each sender to compute. Each loop's cycle mean is an explicit sum of
// the per-block terms (blk_consts); the steady period lam is the largest. The few terms that depend on the period
// itself (PF4's next-block responses m, the RX_S cross terms) are non-increasing in it, so lam = Lam(lam) has one root
// (regula falsi on a scalar). The in0 prefetch is the fixed kernel's (IN0_PFWAIT): the next block's reads go out as
// soon as the sender's own slot frees, so the own-slot loop is a plain cycle (no skip orbit).
// T = each chain's first block + its middle blocks at its period + its last interval (max-plus over the chains), the
// last block's compute and the writer's tail.
// NAT21 (DESIGN.md 2.82 "Price"): a row-major output's doors from the first written unit when they bind (out_door more
// than one writer's own issue, ns units of w each): the router input-port round robin (noc::rr_shares, the saturated
// parking lot) serves the writer that merges last least, so its first unit completes only as the doors drain and its
// other ns - 1 units then run at its own issue (their door share, out_door / (ns cores) each, already in out_door).
// Galaxy 296287 dt_up (11 x 10 writers, 3 units): east writers' first unit 42-51 k cycles against 10-12 k issue, the
// next two 12 k each, the last writer done at 190.7 k (this term: 188.6 k from the first write at 111.5 k)
double rm_door_tail(const Blk& b, double ns) {
    if (!b.rm || b.out_door <= ns * b.w) {
        return b.out_door;
    }
    return b.out_door + (ns - 1.0) * std::max(0.0, b.w - b.out_door / (ns * std::max(1.0, double(b.cores))));
}
struct SimpleOut {
    double span, lam, fill, rho, busy0, c_last, exp0, exp1;  // exp0 / exp1: compute's waits on the in0 / in1 chains
    int bind;  // the binding loop (0: compute)
};
SimpleOut simple_span(const Blk& b, const Cfg& cfg, double act_cyc) {
    const double fk = b.fk;
    const double n = double(b.n0), tpf = b.tpg_first, L0 = b.L0;
    const double c0 = b.din ? C::C_ISS0_BLK / fk : 0.0;
    const double ciss = C::C_ISS0_BLK / fk, ipg = b.iss0pg / fk;
    const double loop0 = C::C_LOOP0 / fk, pkt = C::PKT_CYC / fk;
    const bool pf = b.nslot0 > 2 && b.nbt > 1;  // the in0 prefetch (always, with the fixed kernel)
    // FIT7 I0STEP (DESIGN.md 2.92): without the prefetch every in0 sender reads its block after its own slot frees and
    // its multicast ends; block 0 starts them together (IN0_FIRST_ALL) and, with every sender reading the same pages,
    // nothing breaks the lockstep: each block's read runs at the all-rows rate tpg_first, not the duty-averaged tpg_
    // (Galaxy 294970 / 295425 trb_m1024 4/4 tt: read-window concurrency 7.5-7.9 of 8 in every block). A lighter sender
    // (the remainder row: nby pcm nobm > Mt) finishes block 0 early, reads the next one alone and the rest fall out of
    // step (295425 ttt8_qkv 7/4 tt: 6.1-7.4 of 10 after block 0; dt_dn_fp32 3/7 tr rem: 6.2-8.8 of 11): the duty average.
    // HELD (FIT7, Galaxy 297220): its one move (trb_m1024 in place tt -> amm 4/4/16) measured 1.0036 of the head's pick,
    // a close call with no gain: default off, debug hook 2D_I0STEP=1 opts in (A / B)
    const bool i0step = !pf && b.din && b.nby > 1 && b.nby * b.pcm * b.nobm == b.Mt && debug::get_or("2D_I0STEP", "") == "1";
    const double tp = i0step ? std::max(b.tpg_, tpf) : b.tpg_;
    const double npre = (pf && b.din && 0 < C::IN0_PFCAP && C::IN0_PFCAP < n && n > C::IN0_PFMIN) ? double(C::IN0_PFCAP)
                                                                                                      : n;
    const double nrest = pf ? n - npre : 0.0;
    const double Q = C::Q_RD;
    // the in0 multicast slowed by n_p pages landing on the row links during it (MC_RESP_PG)
    // (after the first packet res: if the pending pages land within the remaining data phase, each adds its flits p_;
    // else they keep landing at one per tpg0 through it and take the share p_ / tpg0 of the links: dd / (1 - share).
    // The share's cap 0.9: PROVENANCE UNKNOWN (a guard against a vanishing denominator; not in DESIGN))
    auto mc_pend = [&](double pend) {
        double d = b.mc0;
        if (pend > 0) {
            double dd = d - b.res;
            dd = pend * b.tpg0 <= dd + b.p_ * pend ? dd + b.p_ * pend : dd / (1.0 - std::min(0.9, b.p_ / b.tpg0));
            d = b.res + dd;
        }
        return d;
    };
    // with the prefetch the multicast starts when the issue of the next block's reads returns (all issued, or only Q
    // left to land); the next block's pages landing after it (past its first packet, res) share the row links
    // (seg0's form: reads land at max(latency + pages at the stream rate, the issue loop's pace + latency); the issue
    // returns at max(its own loop, the landing end - Q_RD pages in flight))
    const double done1 = std::max(c0 + L0 + npre * tp, c0 + npre * ipg + L0);  // from the issue's start
    const double t_end1 = std::max(ciss + npre * ipg, done1 - std::min(npre, Q) * tp);
    const double d_pf = pf ? mc_pend(std::max(0.0, std::min(npre, (done1 - t_end1 - b.res) / b.tpg0))) : b.mc0;
    const bool ra = b.nslot1 > 2 && b.nbt > 1;
    const double tb = b.t_blk, nslot0 = double(b.nslot0), nslot1 = double(b.nslot1);
    const double lp1 = b.tr ? loop0 : 0.0;
    // the loops' cycle means at a trial period lam (each a sum of per-block terms; a slot loop's over its nslot
    // blocks). last: the last block's interval, whose sender iterations issue no next block (no prefetch, no early in1
    // read, so neither their issue nor the terms they bring)
    int bind = 0;  // the binding loop (0: compute; else the up() id)
    std::array<double, 5> cls{};  // the last Lam's maxima per chain
    double x_dz = 0, x_w1 = 0, x_m = 0;  // the last Lam's in0 multicast, in1 window and PF4 term
    auto Lam = [&](double lam, bool last) {
        const bool pf_ = pf && !last, ra_ = ra && !last;
        const double dpf = pf_ ? d_pf : b.mc0;
        // PF4: the next block's in1 responses on the column's multicast links, spread over the period
        // (DESIGN §2.4 PF4: a share (d + x) / T of the overlapping responses crosses during the multicast, so
        // x = ovL d / (T - ovL), at most ovL (every such byte) and ovP (one response packet per entering router per
        // multicast packet). The switch to x = ovL below T = 1.25 ovL: PROVENANCE UNKNOWN (not in DESIGN))
        double m = 0.0;
        if (b.resp1 && ra_) {
            m = std::min({lam > 1.25 * b.resp1 ? b.resp1 * b.mc1 / (lam - b.resp1) : b.resp1, b.resp1, b.ovP});
        }
        // RX_S: each multicast slowed by the other one in flight on the same routers, its window over the period
        // (slowdown = MC_RX_S (FITTED, W4 zones) x the overlap fraction min(1, other window / lam) x its own time)
        const double d0a = dpf + (b.rx_s0 ? b.rx_s0 * std::min(1.0, b.mc1 / lam) * b.mc0 : 0.0);
        const double w1 = b.mc1 + (b.rx_s1 ? b.rx_s1 * std::min(1.0, d0a / lam) * b.mc1 : 0.0);
        const double dz = dpf + (b.rx_s0 ? b.rx_s0 * std::min(1.0, w1 / lam) * b.mc0 : 0.0);
        const double D1 = m + w1;
        x_dz = dz;
        x_w1 = w1;
        x_m = m;
        double L = tb;
        int at = 0;
        cls = {last ? 0.0 : tb, 0.0, 0.0, 0.0, 0.0};
        // each loop by its chain: 0 compute (and the writer between output blocks), 1 the in0 sender's own, 2 the in1
        // sender's own, 3 / 4 the in0 / in1 slot loops (through compute, nslot0 / nslot1 blocks long)
        auto up = [&](double v, int id) {
            const int c = (id == 6 || id == 9) ? 3 : (id == 14 || id == 16 || id == 17) ? 4
                          : (id >= 1 && id <= 7) ? 1 : (id >= 10 && id <= 15) ? 2 : 0;
            cls[c] = std::max(cls[c], v);
            if (v > L) {
                L = v;
                at = id;
            }
        };
        // ---- in0 sender. Every up() is one loop's cycle mean; Lam takes their MAX (the loops run concurrently, the
        // slowest sets the period). Within a loop the terms are SUMMED: they run in turn on one RISC or one stream.
        // A two-block path (k's barrier -> k + 2's read) counts once per two blocks: x 0.5. A slot loop of nslot
        // slots covers nslot blocks: / nslot. DESIGN §2.37 lists the same terms.
        up((n + (last ? 0.0 : b.tern_pg)) * tp, 1);  // the read stream (the rows' DRAM share or the shard's port; GCL5:
                                                     // + the row's addcmul piece, every block but the last)
        if (pf_) {
            const double iss_all = (ciss + npre * ipg) + (nrest > 0 ? ciss + nrest * ipg : 0.0);
            up(iss_all + dz + loop0, 2);                                 // the RISC: issue the next block, multicast
            up((n - std::min(npre, Q)) * tp + dz + loop0 + c0 + L0, 3);  // the issue paced by the request queue
            up(0.5 * (dz + loop0 + c0 + L0 + n * tp), 4);                // block k's barrier to block k + 2's read
            if (nrest > 0) {  // the rest of the next block goes out after the flag: one read latency per block
                up(dz + pkt + c0 + L0 + nrest * tp, 5);
            }
        } else if (pf) {  // the last block: its multicast only
            up(dz + loop0, 2);
        } else {  // no prefetch: read, then multicast
            up(std::max((ciss + n * ipg), c0 + L0 + n * tp) + dz + loop0, 7);
        }
        // own slot (pf: IN0_PFWAIT, the next block's read as soon as compute frees it), multicast, the sender's own
        // compute (it pushes the block when its flag leaves: no flag latency)
        up((tb + std::max(c0 + L0 + n * tp, ciss + n * ipg) + dz) / nslot0, 6);
        up((tb + b.sem + dz + b.fl0) / nslot0, 9);  // the receivers' slots
        // ---- in1 sender (read-ahead: its stream, its RISC loop iss1 + multicast window, the pacing by Q_RD, the
        // two-block path; no read-ahead: read then multicast; then its slot loops)
        // (W32B I1CONC: the block read at this period's read duty, rd1_lam)
        const double r1 = b.r1.at_lam(lam);
        if (ra) {
            up(r1, 10);
            if (ra_) {
                up(b.iss1 + D1 + lp1, 11);
                up(D1 + lp1 + b.L1 + b.rd1_own - b.q1 * r1, 12);
                up(0.5 * (D1 + lp1 + b.L1 + b.rd1_own), 13);
            } else {
                up(D1 + lp1, 11);
            }
            up((tb + b.L1 + b.rd1_own + D1 + b.fl1) / nslot1, 14);
        } else {
            up(std::max(b.iss1, b.L1 + r1) + D1 + lp1, 15);
            up((tb + b.L1 + r1 + D1 + b.fl1) / nslot1, 16);
        }
        up((tb + b.sem + D1 + b.fl1) / nslot1, 17);
        // ---- compute with the reload once per output block; the writer of an output block before the next one's
        // last K block (nob > 1)
        if (b.nbt > 1 && !last) {
            up(tb + b.reload * double(b.nob - 1) / double(b.nbt - 1), 18);
        }
        if (b.nob > 1) {
            const double per_sub = (tb + b.reload) / double(b.nsub);
            up((per_sub + double(b.nsub) * b.w - tb) / double(b.nb), 19);
        }
        bind = at;
        return L;
    };
    // lam = Lam(lam): Lam is non-increasing in lam, so g(lam) = Lam(lam) - lam falls strictly and has one root, in
    // [Lam(inf), Lam(Lam(inf))]; regula falsi (Illinois) on that bracket
    auto root = [&](bool last) {
        double lo = Lam(1e30, last);
        double hi = Lam(lo, last);
        if (!(hi > lo * (1 + 1e-12))) {
            return lo;
        }
        double glo = hi - lo, ghi = Lam(hi, last) - hi;  // glo > 0 >= ghi
        int side = 0;
        for (int i = 0; i < 40 && hi - lo > 1e-9 * hi; ++i) {
            const double x = (lo * ghi - hi * glo) / (ghi - glo);
            const double gx = Lam(x, last) - x;
            if (gx > 0) {
                lo = x;
                glo = gx;
                if (side == -1) {
                    ghi *= 0.5;
                }
                side = -1;
            } else {
                hi = x;
                ghi = gx;
                if (gx == 0) {
                    break;
                }
                if (side == 1) {
                    glo *= 0.5;
                }
                side = 1;
            }
        }
        return hi;
    };
    double lam = tb;
    std::array<double, 5> cl{tb, 0.0, 0.0, 0.0, 0.0}, cl_last{tb, 0.0, 0.0, 0.0, 0.0};
    if (b.nbt > 1) {
        lam = root(false);
        Lam(lam, true);
        cl_last = cls;
        Lam(lam, false);
        cl = cls;
        // the senders' last intervals: their last iteration issues no next block. in0 (prefetch): block n - 1's
        // multicast starts after block n - 2's multicast and loop, or when its reads (issued at iteration n - 2's
        // start, iss_pre before block n - 2's multicast; the rest after that multicast's flag) have landed; a
        // stream-bound sender lands them back to back. Its multicast has no next block's pages to share the links.
        const double dz = x_dz, w1 = x_w1, m = x_m;
        if (pf) {
            const double d_last = b.mc0 + (dz - d_pf);  // (the RX_S term as in the middle)
            double mg;
            if (n * tp >= cl[1] * (1.0 - 1e-12)) {
                mg = n * tp;
            } else {
                const double land = nrest > 0 ? std::max(c0 + L0 + npre * tp - t_end1, dz + pkt + c0 + L0) + nrest * tp
                                              : c0 + L0 + n * tp - t_end1;
                mg = std::max(dz + loop0 + (nrest > 0 ? ciss + nrest * ipg : 0.0), land);
            }
            cl_last[1] = mg + d_last - dz;
        } else {
            cl_last[1] = cl[1];
        }
        // in1 (early read): block n - 1's read was issued at iteration n - 2's start; no PF4 term on its multicast
        if (ra) {
            const double r1 = b.r1.at_lam(lam);  // (W32B I1CONC)
            cl_last[2] = r1 >= cl[2] * (1.0 - 1e-12) ? r1 - m : std::max(w1 + lp1, b.L1 + b.rd1_own - b.iss1 - m);
        } else {
            cl_last[2] = cl[2];
        }
    }
    // ---- fill: block 0's critical path to compute (both senders from t = 0, nothing gated by a slot)
    // A0: in0's first read (at IN0_FIRST_ALL's rate), its prefetch of block 1 when there is one, the multicast slowed
    // by the pages still landing, the flag. B0: in1's first read, its early read of block 1 (read-ahead), PF4's term at
    // the first interval, the multicast and flag.
    double A0;
    {
        const double done0 = std::max(c0 + L0 + n * tpf, c0 + n * ipg + L0);
        double t = std::max(ciss + n * ipg, done0 - std::min(n, Q) * tpf);
        double pend = 0.0;
        if (pf) {
            const double d1 = std::max(std::max(t + c0 + L0, done0) + npre * tp, t + c0 + npre * ipg + L0);
            t = std::max(t + ciss + npre * ipg, d1 - std::min(npre, Q) * tp);
            t = std::max(t, done0);
            pend = std::max(0.0, std::min(npre, (d1 - t - b.res) / b.tpg0));
        } else {
            t = std::max(t, done0);
        }
        A0 = t + mc_pend(pend) + b.fl0;
    }
    double B0;
    {
        const double s1 = b.L1 + b.rd1;
        double t = b.iss1;
        if (ra) {
            const double s2 = std::max(s1 + b.rd1, t + b.L1 + b.rd1_own);
            t = std::max(t + b.iss1, s2 - b.q1 * b.rd1);
        }
        t = std::max(t, s1 + b.ra0);  // (W32B RA0: the slowest reader's block 0, overtaken by early block 1s)
        double m = 0.0;
        if (b.resp1 && ra) {
            const double T_ = b.iss1 + b.mc1 + loop0;
            m = std::min({T_ > 1.25 * b.resp1 ? b.resp1 * b.mc1 / (T_ - b.resp1) : b.resp1, b.resp1, b.ovP});
        }
        B0 = t + m + b.mc1 + b.fl1;
    }
    const double fill = std::max(A0, B0);
    const double nbt = double(b.nbt);
    // compute ends: each chain delivers its first block (the fill for compute and the slot loops, A0 / B0 for the
    // senders' own loops), then one block per its own period, the last one after its last interval (no next block
    // issued); compute takes each block after the one before it (max-plus: the latest chain sets the end)
    // (Validated, not derived exactly: each chain runs at its steady period from its first block, so a start-up stall
    // that simulate shows is missed; the closed form is 0.3-0.6 % under simulate on 3 short programs of 86 hrv runs,
    // and agrees within 0.2 % on the other 83. DESIGN §2.37)
    // FIT4 (DESIGN.md 2.48, FIT2-4): transpose_a's pass needs in0 only (mm2d_compute: C_TR0 before C_WAIT1, the
    // kernel's order, K): a block ends at max(in0 + t_blk, in1 + t_blk - t_tra); the first block's compute end and the
    // in1 chain's last block take the shorter one. Debug hook 2D_TRAOV=0: the block from the later of both (A / B)
    const double ttr = debug::get_or("2D_TRAOV", "1") != "0" ? b.t_tra : 0.0;
    const double fill_c = std::max(A0, B0 - ttr);  // (the compute chain's start: tb after it ends block 0)
    double c_last = std::max(A0 + tb, B0 + tb - ttr) + b.reload;
    if (nbt > 1) {
        // (block n - 2's supply plus compute, or the last block's supply: whichever is later)
        c_last = std::max({fill_c + (nbt - 2.0) * cl[0] + std::max(cl_last[0], tb) + tb,
                           A0 + (nbt - 2.0) * cl[1] + std::max(cl_last[1], tb) + tb,
                           B0 + (nbt - 2.0) * cl[2] + std::max(cl_last[2], tb) + tb - ttr}) +
                 b.reload;
        // a slot loop gates block k on block k - nslot: the first nslot blocks run at compute's pace, then the loop's
        // cycle repeats every nslot blocks, so the last block is j0 = (n - 1) mod nslot blocks past the fill's first
        // compute plus (n - 1 - j0) loop means
        for (const auto& [mu, s] : {std::pair{cl[3], b.nslot0}, std::pair{cl[4], b.nslot1}}) {
            const double j0 = double((b.nbt - 1) % std::max<int64_t>(1, s));
            c_last = std::max(c_last, fill + (j0 + 1.0) * tb + (nbt - 1.0 - j0) * std::max(mu, tb) + b.reload);
        }
    }
    // ---- the writer's tail over the last block's subblocks (closed form: maxima of lines in j, at j = 0 or nsub - 1)
    // avail(j): subblock j of the last block is packed (per_sub each) and its epilogue pass done (pa each: act_cyc per
    // tile on the pack thread, + the bias pass), whichever pipeline form binds; the writer then takes w per subblock
    // in order, so it ends at the latest of: all from the last block's start, all from subblock 0, the last one alone.
    // The routed output (ISR-7) ends at its door / link phase from the first packed subblock.
    const double last_start = c_last - tb - b.reload;
    // NAT12: a math-thread epilogue (hw::act_cyc_arg < 0) holds the math thread per final subblock (per_sub)
    const double mth = b.tiles * hw::act_math_part(act_cyc) / fk;
    // NAT20 (DESIGN.md 2.82 "Price"): a row-major output's units are the last block's subblock rows (nsc subblocks each,
    // then the row's untilize on the compute pipeline); the writer takes a unit when its untilize is done
    const double nsc = b.rm ? double(b.nsub) / double(b.rm_nsr) : 1.0;
    const double ns = b.rm ? double(b.rm_nsr) : double(b.nsub);
    const double per_sub = (tb + b.reload) / ns + nsc * mth + b.rm_u;
    const double pa = nsc * (b.tiles * hw::act_pack_part(act_cyc) / fk + (cfg.bias ? bias_sub_cycles(b.tiles) / fk : 0.0) +
                             b.tern_cyc / fk);
    // PLN2 (DESIGN.md 2.54, PLN-2): the bias tiles reach the cores bias_lat (blk_at) after the in1 sender's last block:
    // that block's delivery on the in1 chain, or after its slot frees (block nbt - 1 - nslot1 computed: at most
    // last_start - (nslot1 - 1) t_blk) and one read, multicast and flag; not after the last block's compute starts
    double b_rdy = -std::numeric_limits<double>::infinity();
    if (cfg.bias) {
        const double chain1 = nbt > 1 ? B0 + (nbt - 2.0) * cl[2] + cl_last[2] : B0;
        const double gated = last_start - (double(b.nslot1) - 1.0) * tb + b.sem + x_m + x_w1 + b.fl1;
        b_rdy = std::min(last_start, std::max(chain1, gated)) + b.bias_lat;
    }
    // GCL5 (C9): the addcmul operands land before the first pass: one core's last piece, issued after block nbt - 2's
    // hand-off (at the latest the last block's start less one block), or after block 0's when it is the only one
    if (b.tern_cyc > 0.0) {
        const double t0 = nbt > 1 ? last_start - tb : fill;
        b_rdy = std::max(b_rdy, t0 + L0 + b.tern_core_pg * tp);
    }
    auto avail = [&](double j) {
        return std::max(last_start + std::max((j + 1) * per_sub + pa, per_sub + (j + 1) * pa), b_rdy + (j + 1) * pa);
    };
    double wr = std::max(last_start, b_rdy) + ns * b.w;
    wr = std::max(wr, avail(0) + ns * b.w);
    wr = std::max(wr, avail(ns - 1) + b.w);
    double span = std::max({wr, c_last, avail(ns - 1)});
    if (b.out_door > 0.0) {
        span = std::max(span, last_start + per_sub + nsc * b.tiles * hw::act_pack_part(act_cyc) / fk + rm_door_tail(b, ns));
    }
    span += b.fence;  // KRN: the posted writes' fence after the last page
    // the in0 read duty (IN0_CONC): the rows' stream busy time over the stream's span
    const double busy0 = n * std::max(tpf, ipg) + (nbt - 1.0) * n * std::max(tp, ipg);
    const double rho = std::min(1.0, busy0 / std::max(1e-9, last_start - b.mc0 - b.fl0));
    // compute's waits (reported): the middle blocks' period above t_blk, on the slower sender chain
    const double wait = nbt > 1 ? (nbt - 2.0) * std::max(0.0, std::max(cl[1], cl[2]) - tb) : 0.0;  // (sender chains)
    return {span, lam, fill, rho, busy0, c_last, cl[1] >= cl[2] ? wait : 0.0, cl[1] >= cl[2] ? 0.0 : wait, bind};
}
}  // namespace
namespace {
// P8 (DESIGN.md 2.39): a lower bound of simple_span at any rho, from its own terms: compute's chain from the fill
// (C_last >= fill + nbt t_blk + reload), the fill from block 0's equations without its waits (in0: the issue, the
// first read at the rows' all-reading rate, the multicast and flag; in1: the first read, multicast and flag), and the
// writer's tail after the last block (the last subblock's activation pass and write, or every subblock's write from
// the first, or the output door from the first subblock). None of these terms depends on rho.
double simple_lb(const Blk& b, const Cfg& cfg, double act_cyc) {
    const double fk = b.fk;
    const double n = double(b.n0), c0 = b.din ? C::C_ISS0_BLK / fk : 0.0, ipg = b.iss0pg / fk;
    const double A0 = c0 + b.L0 + n * std::max(b.tpg_first, ipg) + b.mc0 + b.fl0;
    const double B0 = b.L1 + b.rd1 + b.ra0 + b.mc1 + b.fl1;  // (W32B RA0: as simple_span's B0)
    const double tb = b.t_blk, rl = b.reload, nbt = double(b.nbt);
    const double fill = std::max(A0, B0);
    double c_last = fill + nbt * tb + rl;
    if (b.nbt > 1) {
        // each sender's chain at its stream (at any rho at least the all-reading rate's), its last interval at least
        // a block's compute
        const double tp = b.tpg_;
        const bool ra = b.nslot1 > 2;
        // (W32B I1CONC: the read at one reader reading, at most the read at any period)
        const double r1 = b.r1.at_c(1.0);
        const double cl1 = n * tp, cl2 = ra ? r1 : std::max(b.iss1, b.L1 + r1) + b.mc1;
        c_last = std::max({c_last, A0 + (nbt - 2.0) * cl1 + 2.0 * tb + rl, B0 + (nbt - 2.0) * cl2 + 2.0 * tb + rl});
        // the slot loops (simple_span's, each term at least its rho-free or all-reading value)
        const double ns0 = double(b.nslot0), ns1 = double(b.nslot1);
        const std::array<std::pair<double, int64_t>, 4> loops{
            std::pair{(tb + std::max(c0 + b.L0 + n * tp, C::C_ISS0_BLK / fk + n * ipg) + b.mc0) / ns0, b.nslot0},
            std::pair{(tb + b.sem + b.mc0 + b.fl0) / ns0, b.nslot0},
            std::pair{(tb + b.L1 + (ra ? b.rd1_own : r1) + b.mc1 + b.fl1) / ns1, b.nslot1},
            std::pair{(tb + b.sem + b.mc1 + b.fl1) / ns1, b.nslot1}};
        for (const auto& [mu, sl] : loops) {
            const double j0 = double((b.nbt - 1) % std::max<int64_t>(1, sl));
            c_last = std::max(c_last, fill + (j0 + 1.0) * tb + (nbt - 1.0 - j0) * std::max(mu, tb) + rl);
        }
        // W32B I1CONC: simple_span's period lam is at least compute's t_blk and the in1 sender's own period (stock: its
        // chain's root with the multicast alone, R1Conc::chain_root; read-ahead: its read stream rd1, at which rho = 1),
        // and its binding loop's chain enters C_last as min(A0, B0) + (nbt - 2) lam + 2 t_blk (a sender's or compute's
        // chain) or fill + (j0 + 1) t_blk + (nbt - 1 - j0) lam (a slot loop's): the smallest of these at that lam
        const double lam = std::max(tb, ra ? b.rd1 : b.r1.chain_root(b.iss1, b.L1, b.mc1));
        double t = std::min(A0, B0) + (nbt - 2.0) * lam + 2.0 * tb;
        for (const int64_t sl : {b.nslot0, b.nslot1}) {
            const double j0 = double((b.nbt - 1) % std::max<int64_t>(1, sl));
            t = std::min(t, fill + (j0 + 1.0) * tb + (nbt - 1.0 - j0) * lam);
        }
        c_last = std::max(c_last, t + rl);
    }
    // NAT12: a math-thread epilogue (hw::act_cyc_arg < 0): mth per final subblock on the math thread (after c_last's
    // matmul share: the last subblock's pass ends ns mth after it)
    const double mth = b.tiles * hw::act_math_part(act_cyc) / fk;
    // NAT20: a row-major output's units (simple_span's): subblock rows, each with its untilize
    const double nsc = b.rm ? double(b.nsub) / double(b.rm_nsr) : 1.0;
    const double ns = b.rm ? double(b.rm_nsr) : double(b.nsub), per_sub = (tb + rl) / ns + nsc * mth + b.rm_u;
    const double pa = nsc * (b.tiles * hw::act_pack_part(act_cyc) / fk + (cfg.bias ? bias_sub_cycles(b.tiles) / fk : 0.0));
    double tail = std::max(ns * (nsc * mth + b.rm_u) + pa + b.w, per_sub + pa + ns * b.w - tb - rl);
    if (b.out_door > 0.0) {
        tail = std::max(tail, per_sub + nsc * b.tiles * hw::act_pack_part(act_cyc) / fk + rm_door_tail(b, ns) - tb - rl);
    }
    return c_last + std::max(0.0, tail) + b.fence;  // KRN: the fence, as the prices add it
}
}  // namespace

namespace {
// P6: the price of one configuration at AICLK f: the closed form at the in0 read duty rho it implies (IN0_CONC:
// rho = the duty the price gives, a few rounds of the closed form)
std::pair<double, Terms> simple_at(const BlkPre& pre, uint32_t w_tb, const std::string& fid, const Cfg& cfg, double f,
                                   double act_cyc) {
    double rho = 1.0;
    Blk b = blk_at(pre, f, rho);
    SimpleOut o = simple_span(b, cfg, act_cyc);
    if (b.din && b.nby > 1) {
        for (int i = 0; i < 8 && std::abs(o.rho - rho) >= 0.01; ++i) {
            rho = o.rho;
            b = blk_at(pre, f, rho);
            o = simple_span(b, cfg, act_cyc);
        }
    }
    // The TDP activity (busy core-cycles; DESIGN §1.8, §2.0 Clock): the kernel's busy cycles x DUTY_K, plus per byte
    // clk::k_dram_b() for DRAM traffic (the weight, a DRAM activation, a DRAM output) and k_noc_b() for NoC-only
    // traffic (the activation multicast when nbx > 1, the weight multicast when nby > 1, L1 input / output). The weight
    // is read nobm times, the activation nobw times. SUMMED: they draw on one power budget.
    double busy = double(b.nob) * kernel_busy(b.dtype, fid, b.sh, b.sw, b.pcm, b.pcn, b.Kt, b.nb, b.cyc, b.rl_cyc, b.cores, b.atb, cfg.th, b.tw);
    const double A_bytes = double(b.nobw * b.Mt * b.Kt) * b.atb, W_bytes = double(b.nobm * b.Kt * b.Nt * w_tb);
    const double O_bytes = double(b.Mt * b.Nt * 2048) * b.osc;
    const double dram_bytes = W_bytes + (b.din ? A_bytes : 0.0) + (b.dout ? O_bytes : 0.0) + b.tern_bytes;  // (GCL5)
    const double noc_bytes = (b.nbx > 1 ? A_bytes : 0.0) + (b.nby > 1 ? W_bytes : 0.0) + (b.din ? 0.0 : A_bytes) +
                             (b.dout ? 0.0 : O_bytes);
    busy += clk::k_dram_b() * dram_bytes + clk::k_noc_b() * noc_bytes + out_wreq_busy(b);
    Terms tm;
    tm.f = f;
    tm.cores = uint32_t(b.cores);
    tm.nb = uint32_t(b.nb);
    tm.nslot0 = uint32_t(b.nslot0);
    tm.nslot1 = uint32_t(b.nslot1);
    tm.rho = rho;
    tm.fill = o.fill;
    tm.period = o.lam;
    tm.compute = double(b.nbt) * b.t_blk;
    tm.nob = uint32_t(b.nob);
    tm.exp_in0 = o.exp0;
    tm.exp_in1 = o.exp1;
    tm.out_tail = o.span - o.c_last;
    tm.busy = busy;
    return {o.span, tm};
}
}  // namespace

namespace {
// P8: simple_lb at the clock it implies: the fixed point T = T_lb(clock(busy / T)) (busy as simple_at's: neither rho nor
// the clock enters it). T_lb falls with f and clock(busy / T) rises with T, so h(T) = T_lb(clock(busy / T)) falls and
// the estimate's T (its solve's T(f) >= T_lb(f) at an f with clock(busy / T) >= f) is at or above the fixed point;
// bisected from below as lb_clocked does. The F_MAX value first (a lower bound of it).
double simple_lb_clocked(const BlkPre& pre, uint32_t w_tb, const std::string& dtype, const std::string& fid,
                         const Cfg& cfg, double act_cyc, double thr) {
    const Blk b = blk_at(pre, C::F_MAX, 0.0);
    const uint32_t cores = uint32_t(b.cores);
    const double T0 = period(simple_lb(b, cfg, act_cyc), cores, C::F_MAX);
    if (T0 >= thr) {
        return T0;
    }
    double busy = double(b.nob) * kernel_busy(b.dtype, fid, b.sh, b.sw, b.pcm, b.pcn, b.Kt, b.nb, b.cyc, b.rl_cyc, b.cores, b.atb, cfg.th, b.tw);
    const double A_bytes = double(b.nobw * b.Mt * b.Kt) * b.atb, W_bytes = double(b.nobm * b.Kt * b.Nt * w_tb);
    const double O_bytes = double(b.Mt * b.Nt * 2048) * b.osc;
    const double dram_bytes = W_bytes + (b.din ? A_bytes : 0.0) + (b.dout ? O_bytes : 0.0);
    const double noc_bytes = (b.nbx > 1 ? A_bytes : 0.0) + (b.nby > 1 ? W_bytes : 0.0) + (b.din ? 0.0 : A_bytes) +
                             (b.dout ? 0.0 : O_bytes);
    busy += clk::k_dram_b() * dram_bytes + clk::k_noc_b() * noc_bytes + out_wreq_busy(b);
    auto h = [&](double T) {
        const double f = clk::clock(dtype, fid, busy / (T * 1e3), cfg.dst16);
        return period(simple_lb(blk_at(pre, f, 0.0), cfg, act_cyc), cores, f);
    };
    double lo = T0, hi = h(T0);
    if (hi > T0) {
        if (h(thr) > thr) {  // the fixed point is above thr: enough to skip
            return thr;
        }
        for (int i = 0; i < 12; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (h(mid) > mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    return lo;
}
}  // namespace

namespace {
// P6 debug hook 2D_SIM=1: the 2D estimate by the block simulation (simulate, its rho loop and solve_clock) instead of
// the closed form (A / B only; read once per debug::set generation, per thread)
bool sim_price() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        // Debug hook 2D_SIM (_debug.py): 2D_SIM=1 prices the 2D estimate by simulate (block recursion, rho loop,
        // solve_clock) instead of the closed form; default off (DESIGN §2.37).
        on = debug::get_or("2D_SIM", "") == "1";
        gen = g;
    }
    return on;
}
}  // namespace

std::pair<double, Terms> estimate(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& dtype, const std::string& fid, const Cfg& cfg, Io io,
    uint32_t w_tb, double f_lo, double act_cyc, std::optional<double> f_at) {
    if (!sim_price()) {  // P6 (DESIGN.md 2.37): the closed form
        // T(f) = max(period(span), the dispatch with binaries in cycles / f): FLR (DESIGN §2.27), a model's trace
        // re-sends the binaries, so a program's period is at least their dispatch
        const auto [n_cfg, n_kg] = dispatch_rects_2d(Mt, Nt, cfg);
        const double bin = dispatch::dispatch_cyc(n_cfg, n_kg, true);
        const BlkPre pre = blk_pre(Mt, Kt, Nt, w_tb, fid, cfg, io, dtype);
        auto run = [&](double f) {
            auto [span, tm] = simple_at(pre, w_tb, fid, cfg, f, act_cyc);  // (NAT20: a row-major output's units inside)
            return std::make_pair(std::max(period(span, tm.cores, f), bin / (f * 1e3)), tm);
        };
        if (f_at) {
            auto r = run(*f_at);
            r.second.disp = dispatch_terms_2d(Mt, Nt, cfg, *f_at);
            return r;
        }
        // the AICLK fixed point f = clock(busy / T(f)) (busy does not depend on f), as the simulation's estimate
        // (clk::solve_clock: from F_MAX, tolerance 5e-4 GHz = TIE's resolution, at most 10 rounds, not below f_lo; the
        // chooser passes 0 since PRV-3, DESIGN §2.42; the contour is the die's (clock.hpp; DESIGN §1.8, §2.10))
        auto act = [&](double T, const Terms& tm, double) { return clk::clock(dtype, fid, tm.busy / (T * 1e3), cfg.dst16); };
        auto r = clk::solve_clock<Terms>(run, act, C::F_MAX, 5e-4, 10, f_lo);
        r.state.disp = dispatch_terms_2d(Mt, Nt, cfg, r.f);
        return {r.T, r.state};
    }
    const bool din = io.din;
    const int64_t nby = cdiv(Mt, int64_t(cfg.pcm) * std::max<uint32_t>(1, cfg.nob));
    double bal = 0;
    if (din) {
        bal = in0_bank_balance(Mt, Kt, cfg.ibw, Kt / cfg.ibw);
    }
    const int64_t n0s = 1;
    auto r0 = [&](double f, double rho) {
        const double agg = std::min(in0_cap_bclk(nby, cfg.tr) * f, 8 * C::CH_PG_GBPS) * bal;
        return std::min(C::LINK_B_CLK * f, agg / (1.0 + double(n0s * nby - 1) * std::min(1.0, rho)));
    };
    double warm = 1.0;
    // FLR (DESIGN.md 2.27): the period's floor is the launch's dispatch with binaries (a model's trace re-sends them)
    const auto [n_cfg_, n_kg_] = dispatch_rects_2d(Mt, Nt, cfg);
    const double bin_cyc = dispatch::dispatch_cyc(n_cfg_, n_kg_, true);
    auto per = [&](double span, uint32_t cores, double f) { return std::max(period(span, cores, f), bin_cyc / (f * 1e3)); };
    auto run = [&](double f) {
        double rho = 1.0;
        if (din) {  // IN0_CONC
            rho = std::min(1.0, warm + C::IN0_WARM);
            auto [span, tm] = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc);
            if (tm.rho > rho + 0.01 && rho < 1.0) {
                rho = 1.0;
                std::tie(span, tm) = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc);
            }
            for (int i = 0; i < 8; ++i) {
                const double r = tm.rho;
                if (std::abs(r - rho) < 0.01 || r0(f, r) == r0(f, rho)) {
                    break;
                }
                rho = r;
                std::tie(span, tm) = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc);
            }
            warm = rho;
            return std::make_pair(per(span, tm.cores, f), tm);
        }
        auto [span, tm] = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc);
        return std::make_pair(per(span, tm.cores, f), tm);
    };
    if (f_at) {
        auto r = run(*f_at);
        r.second.disp = dispatch_terms_2d(Mt, Nt, cfg, *f_at);  // TRC: reported (disp_bin: the period's floor, FLR)
        return r;
    }
    auto act = [&](double T, const Terms& tm, double) { return clk::clock(dtype, fid, tm.busy / (T * 1e3), cfg.dst16); };
    auto r = clk::solve_clock<Terms>(run, act, C::F_MAX, 5e-4, 10, f_lo);
    r.state.disp = dispatch_terms_2d(Mt, Nt, cfg, r.f);  // TRC: reported (disp_bin: the period's floor, FLR)
    return {r.T, r.state};
}

// program_2d's kernel-group rectangles: (column 0 | the rest) x (row 0 | the rest), up to 4 (corner, row 0, column 0,
// interior), and the config destination rectangles (one more when there are several groups); they set the dispatch
// terms (dispatch.hpp; TRC, DESIGN §1.10, §2.27 FLR)
std::pair<int64_t, int64_t> dispatch_rects_2d(uint32_t Mt, uint32_t Nt, const Cfg& cfg) {
    const int64_t nbx = cdiv(Nt, int64_t(cfg.pcn) * std::max<uint32_t>(1, cfg.nobw));
    const int64_t nby = cdiv(Mt, int64_t(cfg.pcm) * std::max<uint32_t>(1, cfg.nob));
    const int64_t n_kg = (nbx > 1 ? 2 : 1) * (nby > 1 ? 2 : 1);
    return {n_kg + (n_kg > 1 ? 1 : 0), n_kg};
}

dispatch::Terms dispatch_terms_2d(uint32_t Mt, uint32_t Nt, const Cfg& cfg, double f, int64_t calls) {
    const auto [n_cfg, n_kg] = dispatch_rects_2d(Mt, Nt, cfg);
    return dispatch::terms(n_cfg, n_kg, f, calls);
}

double dram_cyc_per_b() { return clk::k_dram_b(); }
double noc_cyc_per_b() { return clk::k_noc_b(); }

namespace {
std::pair<double, double> lower_bound_impl(
    uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, const std::string& fid, const Cfg& cfg, Io io, uint32_t w_tb,
    const std::string& dtype_in, bool clocked, std::optional<double> T0_known);
}  // namespace

std::pair<double, double> lower_bound(
    uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, const std::string& fid, const Cfg& cfg, Io io, uint32_t w_tb,
    const std::string& dtype_in, bool clocked) {
    return lower_bound_impl(Mt_, Kt_, Nt_, fid, cfg, io, w_tb, dtype_in, clocked, std::nullopt);
}

namespace {
// P7 step 1 (DESIGN.md 2.38): lower_bound's terms by what they depend on. A grid (LbGrid: pcm, pcn, cores and the
// chunk shape) fixes the output door, the in0 / in1 byte terms' shapes and the busy cycles' byte terms; a K block
// (LbIbw) fixes nb, the bank balance, the in1 strip shape and door requests, and their clock-dependent rates (kept at
// F_MAX); a subblock at a K block (LbSub) fixes the pair cycles, the block, compute and output cycles. A
// configuration's bound is then a few max / plus over these (lb_span), with the same operations in the same order as
// the per-configuration lower_bound before: the same values, bit for bit.
struct LbFt {  // the clock-dependent stream terms of one K block at an AICLK f
    double rd0, mc0, agg, rd1, mc1;
    R1Conc r1;  // W32B I1CONC: rd1 (without the response link) at a read concurrency
};
struct LbIbw {
    int64_t ibw, nb, nbt;
    double bal, B0, B1;
    std::shared_ptr<const In1Pre> in1p;
    LbFt fmax{};
};
struct LbSub {
    int64_t sh, sw, rem, ibw;
    double cyc, blk_cyc, rl_cyc, comp_cyc, out_cyc;
    // PLAN1: a row-major output's floors after the first read (lb_rm), cycles: the last block's row untilizes after
    // every K block's compute (rm_cyc), and its first row's untilize then the row writes' busiest door (rm_dcyc, + the
    // door); each with the fence. rm_cyc < 0: not row-major
    double rm_cyc = -1.0, rm_dcyc = 0.0;
};
struct LbGrid {
    int64_t Mt, Kt, Nt, pcm, pcn, nobm, nobw, nob, nbx, nby, cores, nt0, Nt_full;
    Io io;
    uint32_t w_tb;
    std::string dtype;
    const std::string* fid;
    Cfg g;  // the grid's configuration fields (sh, sw, ibw, read-ahead, sender unused)
    bool din, dout, tr, door_on = false;
    double atb, L0, osc, iss0pg, door = 0.0, busy_b0 = 0.0, busy_b1 = 0.0, effr0 = 1.0;
    std::vector<std::pair<int64_t, double>> wcyc;  // writer_subblock_cycles per subblock tiles
    std::deque<LbIbw> ibws;  // (deques: the references lb_cfg hands out stay valid)
    std::deque<LbSub> subs;
    LbGrid(uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, const std::string& fid_, const Cfg& cfg, const Io& io_,
           uint32_t w_tb_, const std::string& dtype_in)
        : Mt(Mt_), Kt(Kt_), Nt(Nt_), pcm(cfg.pcm), pcn(cfg.pcn), io(io_), w_tb(w_tb_), fid(&fid_), g(cfg) {
        g.out_px.clear();
        nobm = std::max<uint32_t>(1, cfg.nob);
        nobw = std::max<uint32_t>(1, cfg.nobw);
        nob = nobm * nobw;
        nbx = cdiv(Nt, pcn * nobw);
        nby = cdiv(Mt, pcm * nobm);
        cores = nbx * nby;
        nt0 = cfg.nt0;
        Nt_full = cfg.Nt_full ? cfg.Nt_full : Nt;
        dtype = dtype_in.empty() ? tb_name(w_tb) : dtype_in;
        din = io.din;
        dout = io.dout;
        tr = cfg.tr;
        atb = cfg.atbv();
        L0 = din ? C::L_PAGE_DRAM : C::L_PAGE_L1;
        osc = cfg.osc();
        iss0pg = C::C_ISS0_PG();
        if (din && rd1_split() && (!tr || rd1_tr_reorient())) {  // KRN RD1_SPLIT (as blk_pre): <= 1 KiB on NoC1
            iss0pg *= double(rd1_pieces(atb));
            effr0 = req_eff(std::min<double>(atb, RD1_MAX)) / req_eff(atb);
        }
        if (dout && nob == 1 && C::out_links() && !cfg.out_px.empty()) {  // ISR-7 (as simulate)
            door_on = true;
            door = out_write_cycles(uint32_t(Mt), uint32_t(Nt), uint32_t(pcm), uint32_t(pcn), tr, cfg.nt0,
                                    cfg.Nt_full ? cfg.Nt_full : uint32_t(Nt), cfg.out_perm, cfg.out_px, 2048.0 * osc);
        }
        const double A_b = double(nobw * Mt * Kt) * atb, W_b = double(nobm * Kt * Nt * w_tb),
                     O_b = double(Mt * Nt * 2048) * osc;
        // the byte terms of the TDP activity (as simple_at's, except that an L1 weight counts as NoC-only bytes here
        // while simple_at counts every weight byte as DRAM: the bound's activity is at most the estimate's)
        busy_b0 = clk::k_dram_b() * ((cfg.l1b ? 0.0 : W_b) + (din ? A_b : 0.0) + (dout ? O_b : 0.0));
        busy_b1 = clk::k_noc_b() * ((nbx > 1 ? A_b : 0.0) + (nby > 1 ? W_b : 0.0) + (din ? 0.0 : A_b) +
                                      (dout ? 0.0 : O_b) + (cfg.l1b ? W_b : 0.0));
    }
    // the stream terms at f, each at its fastest: in0 at rho = 0 (no sharing) capped by the link and the issue loop,
    // in1 with no in0 queueing (in1_req_us at in0 0 GB/s), the multicasts without the RX_S / PF4 terms
    LbFt ft(const LbIbw& q, double f) const {
        LbFt o{};
        double r0;
        if (din) {
            o.agg = std::min(in0_cap_bclk(nby, tr) * f, 8 * C::CH_PG_GBPS * effr0) * q.bal;
            r0 = std::min({C::LINK_B_CLK * f, o.agg, atb * f / iss0pg});
        } else {
            r0 = in0_shard_cap(atb * f / C::C_PG_L1, io, pcm, q.ibw, nby, f);
        }
        o.rd0 = q.B0 / (r0 * 1e3);
        o.mc0 = mcast_us(q.B0, nbx - 1, tr ? double(std::max<int64_t>(1, nbx - 1)) : C::H_WRONG, f);
        o.r1 = R1Conc::of(*q.in1p, f, in1_req_us(f, 0.0, atb), tr, false);  // W32B I1CONC (full = In1Pre::eval)
        o.rd1 = o.r1.full;
        o.mc1 = tr ? mcast_us(q.B1, nby - 1, C::H_WRONG, f) : mcast_col_us(q.B1, nby - 1, f);
        return o;
    }
    const LbIbw& at_ibw(int64_t ibw) {
        for (const auto& q : ibws) {
            if (q.ibw == ibw) {
                return q;
            }
        }
        LbIbw q;
        q.ibw = ibw;
        q.nb = Kt / ibw;
        q.nbt = nob * q.nb;
        q.bal = din ? in0_bank_balance(Mt, Kt, ibw, q.nb) : 1.0;
        q.B0 = double(pcm * ibw) * atb;
        q.B1 = double(ibw * pcn * w_tb);
        q.in1p = in1_pre_shared(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, g.il, g.trb, Kt, g.l1b, g.l1shr, g.l1shc,
                                g.out_perm);
        q.fmax = ft(q, C::F_MAX);
        ibws.push_back(std::move(q));
        return ibws.back();
    }
    double w_cyc_of(int64_t st) {
        for (const auto& [s, w] : wcyc) {
            if (s == st) {
                return w;
            }
        }
        const double w = writer_subblock_cycles(dout ? "dram" : "l1", double(st) * osc, cores, nbx, nby, tr);
        wcyc.emplace_back(st, w);
        return w;
    }
    const LbSub& at_sub(const Cfg& cfg, const LbIbw& q) {
        for (const auto& s : subs) {
            if (s.ibw == q.ibw && s.sh == cfg.sh && s.sw == cfg.sw && s.rem == cfg.rem) {
                return s;
            }
        }
        const int64_t sh = cfg.sh, sw = cfg.sw, ibw = q.ibw, nb = q.nb;
        Cfg c = g;
        c.sh = cfg.sh;
        c.sw = cfg.sw;
        c.rem = cfg.rem;
        LbSub s{sh, sw, int64_t(cfg.rem), ibw, 0, 0, 0, 0, 0};
        s.cyc = cfg_pair_cycles(dtype, c, *fid, w_tb, ibw);
        s.blk_cyc = blk_compute_cycles(dtype, pcm * pcn * ibw, s.cyc, sh, sw, *fid, w_tb, ibw, g.dst16, g.mmb,
                                       c_blk(sh * sw, nb) + (cores > 1 ? C::C_NOCW : 0.0), blkmax_enabled(), g.th, g.tw) +
                    (g.tra ? tra_pass_cycles(double(pcm * ibw)) : 0.0);  // NAT-4: transpose_a
        s.rl_cyc = nb >= 2 ? reload_cycles(pcm * pcn, g.dst16) : 0.0;
        const int64_t nsub = n_subblocks(c);
        // NAT: the bias passes of the last block. PRV-2 (DESIGN §2.42): as the estimate's writer tail (simple_span's
        // avail: subblock j's pass runs once it is packed, so the passes overlap the last block's compute), the last
        // pass ends max(pb, nsub pb - (nsub - 1) per_sub) after the last block's compute. It was nsub pb after it,
        // which put the bound up to 10 % above the estimate on bias cells (one release pick moved by it).
        double bias_tail = 0.0;
        if (g.bias) {
            const double pb = bias_sub_cycles(double(sh * sw)), ns = double(nsub);
            bias_tail = std::max(pb, ns * pb - (ns - 1.0) * (s.blk_cyc + s.rl_cyc) / ns);
        }
        s.comp_cyc = double(nob) * (double(nb) * s.blk_cyc + s.rl_cyc) + bias_tail;
        double w_cyc = w_cyc_of(sh * sw);
        s.out_cyc = double(q.nbt - 1) * s.blk_cyc + double(nsub) * w_cyc;
        if (door_on) {  // ISR-7 (as simulate; KRN: no ack round trip per subblock with posted pages)
            w_cyc = C::C_WPG * double(sh * sw) * osc + ((g.out_perm || posted_out(io, dout)) ? 0.0 : C::RTT_W_DRAM_CYC);
            s.out_cyc = double(q.nbt - 1) * s.blk_cyc + std::max(double(nsub) * w_cyc, (s.blk_cyc + s.rl_cyc) / double(nsub) + door);
        }
        if (posted_out(io, dout)) {  // KRN: the fence after the last page, as the prices add it
            s.out_cyc += fence_cycles(pcm, pcn);
        }
        if (g.rm && sh > 0 && pcm % sh == 0) {  // PLAN1: lb_rm's cycles (every K block's compute, the last block's
                                                // row untilizes, the fence)
            const double ns = double(pcm / sh), uc = rm2d_untilize_row_cycles(pcn, sh, sw, osc);
            const double fc = posted_out(io, dout) ? fence_cycles(pcm, pcn) : 0.0;
            s.rm_cyc = double(q.nbt) * s.blk_cyc + ns * uc + fc;
            s.rm_dcyc = double(q.nbt - 1) * s.blk_cyc + s.blk_cyc / ns + uc + fc;
        }
        subs.push_back(s);
        return subs.back();
    }
};

// one configuration of a grid: its slots and its K block's / subblock's terms
struct LbCfg {
    const LbIbw* q;
    const LbSub* s;
    int64_t nslot0, nslot1;
};

LbCfg lb_cfg(LbGrid& G, const Cfg& cfg) {
    const LbIbw& q = G.at_ibw(cfg.ibw);
    const LbSub& s = G.at_sub(cfg, q);
    const int64_t pcm = G.pcm, pcn = G.pcn, ibw = q.ibw, nb = q.nb;
    const int64_t dbuf = nb > 1 ? 2 : 1;
    const int64_t nslot1 = cfg.read_ahead ? in1_slots(nb) : dbuf;
    int64_t nslot0 = cfg.in0_amm ? in1_slots(nb) : dbuf;
    if (nslot0 > dbuf && double(pcm * ibw * nslot0 * cfg.atbv() + pcn * ibw * nslot1 * G.w_tb) + double(pcm * pcn) * out_l1(cfg.ocbv(), cfg.th, cfg.tw) +
                             double(pcm * (cdiv(pcn, cfg.sw) * cfg.sw - pcn) * cfg.ocbv()) +
                             (cfg.bias ? double(pcn * cfg.bias_tb + cfg.sh * cfg.sw * 4096 * cfg.tw / 32) : 0.0) + cfg.tern_cb() +
                             cfg.rm_cb() >
                             double(cfg.budget)) {  // + the output CB's padded slots (program_2d pcno_cb; VOC) + NAT bias CBs
        nslot0 = dbuf;
    }
    return {&q, &s, nslot0, nslot1};
}

// The per-configuration lower bound of the span (us at f), the MAX of three floors the estimate cannot beat:
// - compute: the first in0 read at the aggregate + every block's compute (and reload, bias);
// - the output: every block but the last, then every subblock's write (or the routed output phase);
// - the slower sender stream (in0: with 3 slots its reads back to back after one latency, else read + multicast per
//   block; at least its multicasts; DRAM in0 at least all rows' pages over the aggregate; in1 alike) + one block's
//   compute.
double lb_span(const LbGrid& G, const LbCfg& c, const LbFt& t, double f) {
    const double fk = f * 1e3;
    const LbIbw& q = *c.q;
    const LbSub& s = *c.s;
    const double L0 = G.L0;
    const double nbt = double(q.nbt);
    double s0 = c.nslot0 > 2 ? L0 + nbt * t.rd0 : nbt * (L0 + t.rd0 + t.mc0);
    s0 = std::max(s0, nbt * t.mc0);
    if (G.din) {
        s0 = std::max(s0, L0 + double(G.nby * q.nbt) * q.B0 / (t.agg * 1e3));
    }
    const double L1b = C::L_RD_IN1;
    // (W32B I1CONC: each block's read at least one reader's, at any read concurrency; and the period at least the in1
    // sender's own (stock: its chain's root; read-ahead: rd1) and a block's compute: of the nbt blocks, at most the
    // slots' first ones run at compute's pace (simple_lb's forms, every start term dropped))
    const double r1c = t.r1.at_c(1.0);
    double s1 = c.nslot1 > 2 ? L1b + nbt * r1c : nbt * (L1b + r1c + t.mc1);
    s1 = std::max(s1, nbt * t.mc1);
    const double tbk = s.blk_cyc / fk, nsl = double(std::max<int64_t>({c.nslot0, c.nslot1, 2}));
    const double lam = std::max(tbk, c.nslot1 > 2 ? t.rd1 : t.r1.chain_root(0.0, L1b, t.mc1));
    const double tl = nbt > nsl ? (nbt - nsl) * lam + nsl * tbk : 0.0;
    double first = 0.0;
    if (G.din) {
        first = L0 + double(G.nby) * q.B0 / (t.agg * 1e3);
    }
    return std::max({first + s.comp_cyc / fk, s.out_cyc / fk, std::max(s0, s1) + s.blk_cyc / fk, tl});
}

double lb_unclocked(const LbGrid& G, const LbCfg& c) {
    return period(lb_span(G, c, c.q->fmax, C::F_MAX), uint32_t(G.cores), C::F_MAX);
}

// PLAN1 (planning time): a row-major output's floor, a lower bound of the estimate (simple_span at any clock f <=
// F_MAX and rho) that lower_bound leaves out. In simple_span compute's chain ends no earlier than in0's first read and
// every K block's compute (c_last >= A0 + nbt t_blk + reload, A0 >= the first read at the aggregate: lb_span's
// `first`), the last block starts at last_start = c_last - t_blk - reload, each of its ns subblock rows untilizes after
// its compute (per_sub >= (t_blk + reload) / ns + rm_u), and the posted writes' fence follows; so
//   span >= avail(ns - 1) + fence >= c_last + ns rm_u + fence                       (the rows' untilizes)
//   span >= last_start + per_sub + rm_door_tail + fence >= ... + out_door + fence  (the row writes' busiest door).
// At F_MAX: every term is cycles / f, the first read's latency and rate fall with the clock, and the door's time
// (rm_door_rows_cycles / f) does not rise with it, so the value is at or below the estimate's at its own clock. The
// reload, epilogue passes and writer issue are left out (each >= 0). Used only to skip a configuration the chooser
// could not pick (it does not order the walk): the picks and prices are unchanged. < 0: not row-major.
// the floor's span at a clock f (us); first: in0's first read at F_MAX (its latency and rate fall with the clock)
double lb_rm_span(const LbGrid& G, const LbCfg& c, const Cfg& cfg, double first, double f) {
    const LbSub& s = *c.s;
    const double fk = f * 1e3;
    double t = first + s.rm_cyc / fk;
    if (G.dout) {  // (blk_at's out_door at f: the writers' NoC as mm2d_program puts them)
        const double od = rm_door_rows_cycles(G.Mt * 32, G.Nt, G.pcn, 2.0 * G.osc, G.nby, f, cfg.rm_wb > 1,
                                              G.tr || cfg.rm_wb > 1 || !rm_noc0_nobank()) / fk;
        t = std::max(t, first + s.rm_dcyc / fk + od);
    }
    return t;
}
// the bound's TDP activity (lb_clocked's: at most the estimate's)
double lb_busy(const LbGrid& G, const LbCfg& c, const Cfg& cfg) {
    const LbSub& s = *c.s;
    double busy = double(G.nob) * kernel_busy(G.dtype, *G.fid, cfg.sh, cfg.sw, G.pcm, G.pcn, G.Kt, c.q->nb, s.cyc,
                                              s.rl_cyc, G.cores, G.atb, cfg.th, cfg.tw);
    busy += G.busy_b0;
    busy += G.busy_b1;  // (NAT-4: an L1 weight's bytes cross the NoC only)
    return busy;
}
double lb_rm_first(const LbGrid& G, const LbCfg& c) {
    return G.din ? G.L0 + double(G.nby) * c.q->B0 / (c.q->fmax.agg * 1e3) : 0.0;
}
// the F_MAX value (< 0: not row-major)
double lb_rm0(const LbGrid& G, const LbCfg& c, const Cfg& cfg) {
    if (c.s->rm_cyc < 0.0) {
        return -1.0;
    }
    return period(lb_rm_span(G, c, cfg, lb_rm_first(G, c), C::F_MAX), uint32_t(G.cores), C::F_MAX);
}
// The floor at the clock its activity allows, from the F_MAX value T0 (as lb_clocked: the estimate's activity is at
// least lb_busy's, so its clock is at most clock(lb_busy / T) and its T at or above the fixed point T =
// floor(clock(lb_busy / T))). The span is convex piecewise linear in 1 / f (fixed_clock's form): the cycle terms are
// b / f and the door's per-segment max(cycles / f, ns) sums.
double lb_rm_clk(const LbGrid& G, const LbCfg& c, const Cfg& cfg, double T0) {
    const double first = lb_rm_first(G, c);
    const uint32_t cores = uint32_t(G.cores);
    const double busy = lb_busy(G, c, cfg);
    if (const auto& cv = clk::curve_cached(G.dtype, *G.fid, cfg.dst16); cv.monotone) {
        return clk::fixed_clock(
                   [&](double f) { return f == C::F_MAX ? T0 : period(lb_rm_span(G, c, cfg, first, f), cores, f); },
                   busy, cv)
            .second;
    }
    auto h = [&](double T) {
        const double f = clk::clock(G.dtype, *G.fid, busy / (T * 1e3), cfg.dst16);
        return period(lb_rm_span(G, c, cfg, first, f), cores, f);
    };
    double hi = h(T0), lo = T0;
    if (hi > T0) {
        for (int i = 0; i < 12; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (h(mid) > mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    return lo;
}

std::pair<double, double> lb_clocked(const LbGrid& G, const LbCfg& c, const Cfg& cfg, double T0) {
    const LbIbw& q = *c.q;
    const auto span_at = [&](double f) { return lb_span(G, c, G.ft(q, f), f); };
    const double busy = lb_busy(G, c, cfg);
    // PSF step 4: the clock's fixed point in closed form (span_at is convex piecewise linear in 1 / f)
    // (the bound at the clock its own activity allows: T = T_lb(clock(busy / T)); a contour that is not monotone in the
    // activity falls back to 12 bisection steps from below; DESIGN §2.36, clock.hpp fixed_clock)
    const uint32_t cores = uint32_t(G.cores);
    if (const auto& cv = clk::curve_cached(G.dtype, *G.fid, cfg.dst16); cv.monotone) {
        const auto [f, T] = clk::fixed_clock(
            [&](double f) { return f == C::F_MAX ? T0 : period(span_at(f), cores, f); }, busy, cv);
        return {T, f};
    }
    auto h = [&](double T) {
        const double f = clk::clock(G.dtype, *G.fid, busy / (T * 1e3), cfg.dst16);
        return period(span_at(f), cores, f);
    };
    double hi = h(T0);
    double lo = T0;
    if (hi > T0) {
        for (int i = 0; i < 12; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (h(mid) > mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    return {lo, clk::clock(G.dtype, *G.fid, busy / (lo * 1e3), cfg.dst16)};
}

// PSF step 2: T0_known = this configuration's unclocked bound already computed (the chooser keeps it): the same value
std::pair<double, double> lower_bound_impl(
    uint32_t Mt_, uint32_t Kt_, uint32_t Nt_, const std::string& fid, const Cfg& cfg, Io io, uint32_t w_tb,
    const std::string& dtype_in, bool clocked, std::optional<double> T0_known) {
    LbGrid G(Mt_, Kt_, Nt_, fid, cfg, io, w_tb, dtype_in);
    const LbCfg c = lb_cfg(G, cfg);
    const double T0 = T0_known ? *T0_known : lb_unclocked(G, c);
    if (!clocked) {
        return {T0, 0.0};
    }
    return lb_clocked(G, c, cfg, T0);
}
}  // namespace

// ---------------------------------------------------------------------------------------------------- chooser
namespace {

std::vector<int64_t> divs(int64_t x) {
    std::vector<int64_t> d;
    for (int64_t i = 1; i <= x; ++i) {
        if (x % i == 0) {
            d.push_back(i);
        }
    }
    return d;
}

// PSF step 2 (DESIGN.md 2.36): the candidates grid by grid. A grid is one (orientation, output blocks per core, gy, gx)
// of candidates(): its pcm / pcn, cores and every bound term but the K block, the subblock, the sender and read-ahead
// are fixed. grids_of lists them in candidates()' order, grid_cfgs expands one in that order, so candidates() is the
// concatenation and a configuration's place in it is (its grid's order, its index in the grid).
struct Grid {
    bool tr = false;
    int64_t nob = 1, nobw = 1, gy = 1, gx = 1, pcm = 1, pcn = 1;
    uint32_t order = 0;
    double gb = 0.0;  // the grid bound (ChunkState)
};

struct SubOpt {
    int64_t sh, sw;
    bool pad;
    int64_t rem;
};
struct SubList {  // P7: at most eight subblocks (three + W32's taller ones), no allocation
    std::array<SubOpt, 8> v{};
    size_t n = 0;
    void push_back(const SubOpt& o) { v[n++] = o; }
    void reserve(size_t) {}
    bool empty() const { return n == 0; }
    const SubOpt* begin() const { return v.data(); }
    const SubOpt* end() const { return v.data() + n; }
};

// AMM_2D_FORCE (CMO debug hook, C++ only, DESIGN.md 2.32): "pcm:pcn:ibw:sh:sw:gx:gy:in0:rem[:ra]" keeps only the 2D
// configurations that match ("-" = any field; in0 amm | tt; W32: ra 0 | 1, the read-ahead in1 sender) - to time a given
// 2D pick on hardware
// (an environment variable read by force_filter(), not a _debug.py table entry; default unset: no filter)
struct ForceFilter {
    bool on = false;
    std::vector<std::string> fs;
    bool keep(const Cfg& c) const {
        if (!on) {
            return true;
        }
        auto ok = [&](size_t i, uint32_t v) { return fs[i] == "-" || uint32_t(std::stoul(fs[i])) == v; };
        return ok(0, c.pcm) && ok(1, c.pcn) && ok(2, c.ibw) && ok(3, c.sh) && ok(4, c.sw) && ok(5, c.grid_x) &&
               ok(6, c.grid_y) && (fs[7] == "-" || (fs[7] == "amm") == c.in0_amm) && ok(8, c.rem) &&
               ok(9, c.read_ahead ? 1u : 0u);
    }
};
ForceFilter force_filter() {
    ForceFilter ff;
    if (const char* e = std::getenv("AMM_2D_FORCE"); e != nullptr && *e) {
        ff.on = true;
        std::string cur;
        for (const char* p = e;; ++p) {
            if (*p == ':' || *p == '\0') {
                ff.fs.push_back(cur);
                cur.clear();
                if (*p == '\0') {
                    break;
                }
            } else {
                cur.push_back(*p);
            }
        }
        ff.fs.resize(10, "-");
    }
    return ff;
}

std::vector<Grid> grids_of(int64_t Mt, int64_t Nt, std::pair<uint32_t, uint32_t> grid, const CandKw& kw) {
    std::vector<Grid> out;
    out.reserve(size_t(2) * std::max<uint32_t>(1, kw.nob) * std::max<uint32_t>(1, kw.nobw) * grid.first * grid.second);
    const std::vector<bool> orients = kw.tr_only ? std::vector<bool>{true} : (kw.tr ? std::vector<bool>{false, true}
                                                                                   : std::vector<bool>{false});
    uint32_t order = 0;
    for (bool orient : orients) {
        for (uint32_t nb_ = 1; nb_ <= std::max<uint32_t>(1, kw.nob); ++nb_) {
            for (uint32_t nw_ = 1; nw_ <= std::max<uint32_t>(1, kw.nobw); ++nw_) {
                if (nb_ * nw_ < std::max<uint32_t>(1, kw.nob_min)) {
                    continue;
                }
                const auto g = orient ? std::make_pair(grid.second, grid.first) : grid;
                const int64_t nob = nb_, nobw = nw_;
                for (int64_t gy = 1; gy <= int64_t(g.second); ++gy) {
                    const int64_t pcm = cdiv(Mt, gy * nob);
                    if (cdiv(Mt, pcm * nob) != gy || (nob > 1 && (gy < 2 || cdiv(Mt, pcm) <= (gy - 1) * nob))) {
                        continue;
                    }
                    for (int64_t gx = 1; gx <= int64_t(g.first); ++gx) {
                        const int64_t pcn0 = cdiv(Nt, gx * nobw);
                        if (cdiv(Nt, pcn0 * nobw) != gx || gx * gy < 2 || (nobw > 1 && cdiv(Nt, pcn0) <= (gx - 1) * nobw)) {
                            continue;
                        }
                        if (kw.ochunk && (pcn0 * nobw > kw.ochunk || nobw > 1)) {
                            continue;  // GCL4 (C8): one output block per core, in at most two chunks (amm_och.h)
                        }
                        Grid G;
                        G.tr = orient;
                        G.nob = nob;
                        G.nobw = nobw;
                        G.gy = gy;
                        G.gx = gx;
                        G.pcm = pcm;
                        G.pcn = pcn0;  // PCN_WIDEN off
                        G.order = order++;
                        out.push_back(G);
                    }
                }
            }
        }
    }
    return out;
}

// the grid's subblock choices in candidates()' order ((sh, sw0), the padded (sh, swp), then the remainder one);
// empty when a pair epilogue's widths are odd
SubList grid_subs(int64_t pcm, int64_t pcn, int64_t Nt, const std::string& fid, const CandKw& kw) {
    const bool pair = kw.pair;
    auto ev = [&](int64_t d) { return !pair || d % 2 == 0; };
    SubList all;
    const int64_t last = Nt - (cdiv(Nt, pcn) - 1) * pcn;  // the last block's columns
    if (pair && (pcn % 2 || last % 2)) {
        return all;
    }
    // P7: the largest divisor <= 4 (with ev) found directly, the at most three subblocks listed in the sets' order
    // ((sh, sw0, false) < (sh, swp, true) as swp > sw0; then the remainder one): the same list
    auto best_div = [&](int64_t x, bool need_ev) {
        int64_t b = 0;
        for (int64_t d = 1; d <= 4 && d <= x; ++d) {
            if (x % d == 0 && (!need_ev || ev(d))) {
                b = d;
            }
        }
        return b;
    };
    int64_t sh = 1;
    if (pcn == 1) {
        sh = std::max<int64_t>(1, best_div(pcm, false));
    }
    const int64_t sw0 = best_div(std::gcd(pcn, last), true), swp = best_div(pcn, true);
    all.reserve(3);
    all.push_back({sh, sw0, false, 0});
    // NAT / NWT R2: matmul_block (transposed in1 tiles): no padded subblock
    if (swp > sw0 && fid != "HiFi4" && !kw.trb && !kw.mmb) {
        all.push_back({sh, swp, true, 0});
    }
    // W32 (DESIGN §2.46 BLK-2): taller subblocks at pcn > 1, sh x sw <= 4 tiles (the fp32 Dst half), whole widths only.
    // sw < sh runs matmul_block with the weight tile reused down the rt rows (one SrcA unpack per column and K step);
    // sw >= sh runs the row loop, a row at a time. Debug hook 2D_SHN=1 (experiment; default off).
    if (pcn > 1 && !kw.trb && !kw.mmb && shn_enabled()) {
        for (int64_t h = 2; h <= 4 && h <= pcm; ++h) {
            if (pcm % h) {
                continue;
            }
            for (int64_t w = 1; w * h <= 4 && w <= pcn; ++w) {
                if (pcn % w == 0 && last % w == 0 && ev(w)) {
                    all.push_back({h, w, false, 0});
                }
            }
        }
    }
    if (kw.rem && !kw.trb && !kw.mmb && sh == 1) {  // REM_SUB
        int64_t swr = !pair ? 4 : (pcn >= 4 ? 4 : 2);
        swr = std::min(swr, pcn);
        const int64_t r = pcn % swr;
        if (r && swr > std::max(sw0, fid != "HiFi4" ? swp : sw0) && ev(r)) {
            all.push_back({1, swr, false, r});
        }
    }
    return all;
}

// the K block (ibw) search cap per grid: a search-space limit, not a cost (DESIGN §2.4 Candidates: "ibw = the divisors
// of Kt up to a cap"). The values 40 / max(16, Kt / 16) / 16: PROVENANCE UNKNOWN (ported from _cost2d.candidates)
int64_t grid_cap(int64_t pcm, int64_t pcn, int64_t Kt) {
    return (pcn == 1 && pcm <= 2) ? 40 : (pcm >= 2 ? std::max<int64_t>(16, Kt / 16) : 16);
}

bool ibw_ok(int64_t ibw, int64_t cap, int64_t only) { return !((ibw > cap && ibw != only) || (only && ibw != only)); }

// one grid's configurations in candidates()' order (the inner loops of the former candidates_one)
void grid_cfgs(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& fid, int64_t w_tb, uint32_t budget,
               const CandKw& kw, const Grid& G, const ForceFilter& ff, const std::vector<int64_t>& kdivs,
               std::vector<Cfg>& out, bool first_only = false) {
    const bool tr = G.tr;
    const int64_t nob = G.nob, nobw = G.nobw, pcm = G.pcm, pcn = G.pcn, gx = G.gx, gy = G.gy;
    std::vector<bool> in0s{false, true};  // ("tt", "amm")
    if (kw.tt_only || kw.tra) {  // (NAT-4: transpose_a reads in0 with the tt sender's swapped strides)
        in0s = {false};
    }
    if (nob * nobw > 1 || kw.amm_only || kw.tern) {  // (GCL5 C9: the addcmul reads ride automatmul's in0 sender)
        in0s = kw.tt_only ? std::vector<bool>{} : std::vector<bool>{true};
    }
    if (kw.tern && (nob * nobw > 1 || kw.tra)) {  // GCL5 (C9): one output block per core (mm2d_program)
        return;
    }
    if (kw.kspl) {  // GCL4 (two-tensor input): automatmul's in0 sender reads the two tensors (AMM_IN0_KSPL)
        if (kw.tt_only || kw.tra) {
            return;
        }
        in0s = {true};
    }
    const auto all = grid_subs(pcm, pcn, Nt, fid, kw);
    const int64_t cap = grid_cap(pcm, pcn, Kt);
    std::vector<bool> ras{false};
    // the read-ahead in1 sender (strips) is a candidate at pcn > 1, Mt >= 4, untransposed (DESIGN §2.4 CB depths); W32
    // (DESIGN §2.46): at any pcm (was pcm <= 2; debug hook 2D_RAPCM=0 restores that)
    if ((pcm <= 2 || rapcm_enabled()) && pcn > 1 && Mt >= 4 && !tr && nob == 1 && !kw.il) {  // (NAT il: the stock read)
        ras = {false, true};
    }
    for (const auto& [sh_, sw_, pad, rw] : all) {
        for (bool ra : ras) {
            for (bool in0 : in0s) {
                for (int64_t ibw : kdivs) {
                    if (!ibw_ok(ibw, cap, kw.ibw_only)) {
                        continue;
                    }
                    if (kw.kspl && kw.kspl % ibw != 0) {  // GCL4 (two-tensor input): a K block inside one tensor
                        continue;
                    }
                    const int64_t nb = Kt / ibw;
                    if (nob * nobw > 1 && nb < 3) {
                        continue;
                    }
                    const int64_t s1 = ra ? in1_slots(nb) : std::min<int64_t>(nb, 2);
                    // the output CB keeps one full sw-wide slot per subblock (program_2d pcno_cb, VOC)
                    const int64_t pcn_o = cdiv(pcn, sw_) * sw_;
                    const double bias_b = (kw.bias ? double(pcn * kw.bias_tb + sh_ * sw_ * 4096 * kw.tw / 32) : 0.0) +
                                          (kw.tra ? double(pcm * ibw * 2 * kw.atb) : 0.0) +  // NAT-4
                                          // GCL5 (C9): the addcmul operands' CBs (Cfg::tern_cb)
                                          (kw.tern ? double(pcm * pcn) * kw.ta_tb +
                                                         double(kw.tern == 2 ? pcn : pcm * pcn) * kw.tbb +
                                                         (kw.bias ? 0.0 : double(sh_ * sw_ * 4096))
                                                   : 0.0);
                    // NAT22-2 (DESIGN.md 2.99): a row-major output keeps CB 4's one subblock row (sh x pcn_o tiles) beside the
                    // block's row-major CB (CB_RM, the pcm x pcn_o tiles counted as the tiled output CB here)
                    const double rm_b = kw.rm ? double(sh_ * pcn_o * kw.ocb) : 0.0;
                    if (double(pcm * ibw * 2 * kw.atb + s1 * pcn * ibw * w_tb) + double(pcm * pcn) * out_l1(kw.ocb, kw.th, kw.tw) +
                            double(pcm * (pcn_o - pcn) * kw.ocb) + bias_b + rm_b >
                        double(budget)) {
                        continue;
                    }
                    Cfg c;
                    c.grid_x = tr ? gy : gx;
                    c.grid_y = tr ? gx : gy;
                    c.pcm = pcm;
                    c.pcn = pcn;
                    c.ibw = ibw;
                    c.sh = sh_;
                    c.sw = sw_;
                    c.pad = pad;
                    c.read_ahead = ra;
                    c.in0_amm = in0;
                    c.Mt = Mt;
                    c.Nt = Nt;
                    c.budget = budget;
                    c.cores = gx * gy;
                    c.l1acc = nb > 2;
                    if (kw.oscale != 1.0) {
                        c.oscale = kw.oscale;
                    }
                    if (kw.ocb != 2048) {
                        c.ocb = kw.ocb;
                    }
                    if (kw.atb != 2048) {
                        c.atb = kw.atb;
                    }
                    c.bias = kw.bias;
                    c.il = kw.il;
                    c.trb = kw.trb;
                    c.mmb = kw.mmb;
                    c.l1b = kw.l1b;
                    c.l1shr = kw.l1shr;
                    c.l1shc = kw.l1shc;
                    c.tra = kw.tra;
                    c.rm = kw.rm;  // NAT12b
                    c.rm_wb = kw.rm ? kw.out_perm : 0;  // NAT20: the writers' AMM_OUT_PERM_WB (0: a natural read, R2D)
                    c.th = kw.th;  // NAT7: tiny activation tiles
                    c.bias_tb = kw.bias_tb;
                    c.tw = kw.tw;  // NAT8
                    c.tern = kw.tern;  // GCL5 (C9)
                    c.ta_tb = kw.ta_tb;
                    c.tbb = kw.tbb;
                    c.tern_s1 = kw.tern_s1;
                    c.rem = rw;
                    c.tr = tr;
                    c.nob = nob;
                    c.nobw = nobw;
                    if (ff.keep(c)) {
                        out.push_back(c);
                        if (first_only) {
                            return;
                        }
                    }
                }
            }
        }
    }
}

// The tie-break inside the TIE band (DESIGN §2.0 Ties): the measured-better in0 sender (amm below HiFi4 at pcm <= 8,
// tt at HiFi4: mtp_fc M=512 25.4 -> 21.1 us, router M=2048 85.9 vs 93.2; DESIGN §2.4 amm in0 sender), then the stock in1
// sender over the read-ahead one (W32, DESIGN §2.46: a tie flip to it measured +0.5 / +1.3 % on Galaxy l8_qkv_p1k, exabox
// 288858; the read-ahead holds block k's multicast for block k + 1's issue), then fewer cores
std::tuple<bool, bool, int64_t> pref(const Cfg& c, const std::string& fid) {
    const bool measured_amm = c.pcm <= 8 && fid != "HiFi4";
    return {c.in0_amm == measured_amm, !c.read_ahead, -int64_t(c.cores)};
}

// The grid bound: lower bounds of lower_bound(..) for every configuration of the grid, from the terms of span_at that
// do not need the K block, subblock, sender or read-ahead, each at its least over them:
//  - compute: nob (Kt pcm pcn cyc + nb (c_blk + C_NOCW + tra) + reload), cyc at its least over the grid's subblocks at
//    the largest K block (pair cycles fall with the K depth), nb at its least, c_blk at least C_BLK_FB_1, the reload
//    only when every K block leaves nb >= 2; plus the first in0 read (DRAM in0) at the bank balance's upper bound 1;
//  - the in1 stream: per K row the widest column's bytes over its link, all columns' bytes over the row-0 aggregate
//    (the transposed: c1 aggregate and its per-reader share), the column multicast's fixed and per-packet cycles;
//  - the in0 stream: the rows' pages at the fastest page rate (balance 1), with DRAM in0 the rows of all nby senders
//    over the aggregate; plus one block's compute at the least.
// Each term is a + b / f (a, b >= 0), so the bound holds at any AICLK. unclocked(): at F_MAX (period() is monotone),
// scaled by (1 - 1e-9) against rounding (the sums run in another order). clocked(): the same terms at the clock of the
// least TDP activity of the grid (busy_lo: the busy cycles' least over the configurations, u duty_k(c / u) at its least
// over u >= u_lo, which is at u_lo or a duty knot; the byte terms are the grid's), solved as lower_bound solves it.
struct GridLB {
    bool none = true;  // no configuration
    int64_t cores = 1, nob = 1, nby = 1, nbx = 1, pcm = 1, Kt = 1, nb_lo = 1;
    bool tr = false, din = true;
    double comp = 0, blk = 0, L0 = 0, atb = 2048, cap0 = 0, A_ = 0;
    double s1_link = 0, s1_tot = 0, s1_per = 0, s1_mc = 0;  // cycles at 1 GHz-ms scale: divided by f below
    double iss0pg = 0, busy_lo = 0;
    const std::string *dt = nullptr, *fid = nullptr;  // (the ChunkState's)
    bool dst16 = false;
    double span(double f) const {
        const double fk = f * 1e3;
        const double aggmax = std::min(cap0 * f, 8 * C::CH_PG_GBPS);
        const double first = din ? L0 + double(nby * pcm) * atb / (aggmax * 1e3) : 0.0;
        const double agg1 = A_ * f;
        double s1 = std::max(s1_link / (C::LINK_B_CLK * fk), s1_tot / (agg1 * 1e3));
        if (tr) {
            s1 = std::max(s1, s1_per / (agg1 * 1e3));
        }
        s1 = std::max(s1, s1_mc / fk);
        s1 *= double(nob);
        const double r0max = din ? std::min({C::LINK_B_CLK * f, aggmax, atb * f / iss0pg}) : atb * f / C::C_PG_L1;
        double s0 = L0 + double(nob * Kt * pcm) * atb / (r0max * 1e3);
        if (din) {
            s0 = std::max(s0, L0 + double(nby * nob * Kt * pcm) * atb / (aggmax * 1e3));
        }
        return std::max(first + comp / fk, std::max(s0, s1) + blk / fk);
    }
    double unclocked() const {
        return none ? std::numeric_limits<double>::infinity() : period(span(C::F_MAX), uint32_t(cores), C::F_MAX) * (1.0 - 1e-9);
    }
    double clocked() const {
        if (none) {
            return std::numeric_limits<double>::infinity();
        }
        const double T0 = period(span(C::F_MAX), uint32_t(cores), C::F_MAX);
        const auto& cv = clk::curve_cached(*dt, *fid, dst16);
        if (!cv.monotone) {
            return T0 * (1.0 - 1e-9);
        }
        // the configurations' clocked bounds are the exact fixed points (fixed_clock): the grid's is below each
        const auto [f, T] = clk::fixed_clock([&](double f) { return period(span(f), uint32_t(cores), f); }, busy_lo, cv);
        (void)f;
        return std::max(T0, T) * (1.0 - 1e-9);
    }
};

// NOB1 (DESIGN.md 2.110, planning time): the grid bound's per-block part. The subblocks' least pair cycles at the
// largest K block, the block count, the reload and the duty-weighted busy cycles per core depend on the block (pcm, pcn)
// and the chunk's width (its last block's columns) only, not on the grid's core counts, orientation or output blocks.
// One plan call (both nob passes, every chunk shape) computes each once (PcMemo, keyed (Nt, pcm, pcn); everything else
// they read is fixed for the call: Kt, dtype, fidelity, w_tb, the candidate filters, dst16). Same values, bit for bit.
struct PcPart {
    bool none = true;  // no configuration (no subblock, or no K block under the cap)
    int64_t nb_lo = 1;
    double cyc = 0.0, rl = 0.0, g = 0.0;
};
struct PcMemo {
    std::unordered_map<uint64_t, PcPart> m;
};
// the grid bounds' call-wide constants (debug hooks and the contour's activity weights), read once per chunk shape
// instead of once per grid (NOB1; the same values)
struct LbConst {
    bool blkmax = false;
    double fb_min = 0.0, iss0pg = 0.0, in0k = 1.0, kd = 0.0, kn = 0.0;
    explicit LbConst(const CandKw& kw)
        : blkmax(blkmax_enabled()), fb_min(cblk_fb_min()), iss0pg(C::C_ISS0_PG()),
          in0k(clk::in0_k(double(kw.atb) / 1024.0)), kd(clk::k_dram_b()), kn(clk::k_noc_b()) {}
};

PcPart pc_part(int64_t Kt, int64_t Nt, int64_t pcm, int64_t pcn, const std::string& dt, const std::string& fid,
               uint32_t w_tb, const CandKw& kw, bool dst16, const std::vector<int64_t>& kdivs,
               const std::vector<double>& knots, const std::vector<double>& knot_k) {
    PcPart r;
    const auto subs = grid_subs(pcm, pcn, Nt, fid, kw);
    const int64_t cap = grid_cap(pcm, pcn, Kt);
    int64_t ibw_max = 0;
    for (int64_t d : kdivs) {
        if (ibw_ok(d, cap, kw.ibw_only)) {
            ibw_max = std::max(ibw_max, d);
        }
    }
    if (subs.empty() || ibw_max == 0) {
        return r;  // no configuration
    }
    r.none = false;
    double cyc = std::numeric_limits<double>::infinity();
    for (const auto& so : subs) {
        Cfg c;
        c.pcm = pcm;
        c.pcn = pcn;
        c.sh = so.sh;
        c.sw = so.sw;
        c.rem = so.rem;
        c.dst16 = dst16;
        c.th = kw.th;  // NAT7: tiny tiles' pair (the bound stays at or below the candidates' price)
        if (kw.tw != 32) {  // NAT8: 32x16 tiles: the pair on the in1 32x16 MOP (matmul_block), as the candidates
            c.tw = kw.tw;
            c.mmb = true;
        }
        cyc = std::min(cyc, cfg_pair_cycles(dt, c, fid, w_tb, ibw_max));
    }
    r.cyc = cyc;
    const int64_t nb_lo = Kt / ibw_max;
    r.nb_lo = nb_lo;
    const double rl = nb_lo >= 2 ? reload_cycles(pcm * pcn, dst16) : 0.0;
    r.rl = rl;
    // busy_lo (lower_bound's busy: nob kernel_busy + the grid's byte terms): the per-core busy cycles at the least duty_k
    const double u_lo = double(pcm * pcn * Kt) * cyc + double(nb_lo) * (cblk_fb_min() + C::C_NOCW) + rl;
    const double cc = double(mv_pair_cycles(fid, kw.th, kw.tw) * pcm * pcn * Kt);  // NAT14 / NAT8: th 8 / 16 or tw 16: 8 MVMULs
    // (TINY4: th < 32: the least over the subblock classes, the configurations' subblocks being unknown here)
    double g = u_lo * clk::duty_k_th_min(dt, fid, cc / u_lo, kw.th, false);
    for (size_t i = 0; i < knots.size(); ++i) {  // (P7: duty_k at the knots once per chunk shape: knot_k)
        const double d = knots[i];
        if (d > 0 && cc / d > u_lo) {
            g = std::min(g, (cc / d) * knot_k[i]);
        }
    }
    r.g = g;
    return r;
}

GridLB grid_lb(int64_t Mt, int64_t Kt, int64_t Nt, const std::string& dt, const std::string& fid, const Io& io,
               uint32_t w_tb, const CandKw& kw, const Grid& G, int64_t Nt_full, int64_t nt0, uint32_t perm, bool dst16,
               const std::vector<int64_t>& kdivs, const std::vector<double>& knots, const std::vector<double>& knot_k,
               PcMemo* memo, const LbConst& K) {
    GridLB b;
    const int64_t pcm = G.pcm, pcn = G.pcn;
    const int64_t nob = G.nob * G.nobw;
    const int64_t nbx = cdiv(Nt, pcn * G.nobw), nby = cdiv(Mt, pcm * G.nob);
    const int64_t cores = nbx * nby;
    PcPart own;
    const PcPart* pp = &own;
    if (memo && Nt < (int64_t(1) << 21) && pcm < (int64_t(1) << 21) && pcn < (int64_t(1) << 21)) {
        const uint64_t key = (uint64_t(Nt) << 42) | (uint64_t(pcm) << 21) | uint64_t(pcn);
        auto [it, fresh] = memo->m.try_emplace(key);
        if (fresh) {
            it->second = pc_part(Kt, Nt, pcm, pcn, dt, fid, w_tb, kw, dst16, kdivs, knots, knot_k);
        }
        pp = &it->second;
    } else {
        own = pc_part(Kt, Nt, pcm, pcn, dt, fid, w_tb, kw, dst16, kdivs, knots, knot_k);
    }
    if (pp->none) {
        return b;  // no configuration
    }
    b.none = false;
    b.dt = &dt;
    b.fid = &fid;
    b.dst16 = dst16;
    const double cyc = pp->cyc;
    b.cores = cores;
    b.nob = nob;
    b.nby = nby;
    b.nbx = nbx;
    b.pcm = pcm;
    b.Kt = Kt;
    b.tr = G.tr;
    b.din = io.din;
    const int64_t nb_lo = pp->nb_lo;
    b.nb_lo = nb_lo;
    const double nocw = K.blkmax ? 0.0 : (cores > 1 ? C::C_NOCW : 0.0);  // (FIT4: may hide in the unpack's slack)
    const double fbm = K.blkmax ? 0.0 : K.fb_min;
    const double tra = kw.tra ? tra_pass_cycles(double(pcm)) : 0.0;
    const double rl = pp->rl;
    b.comp = double(nob) * (double(Kt * pcm * pcn) * cyc + double(nb_lo) * (fbm + nocw + tra) + rl);
    b.blk = double(pcm * pcn) * cyc + fbm + nocw + tra;
    b.atb = double(kw.atb);
    b.L0 = io.din ? C::L_PAGE_DRAM : C::L_PAGE_L1;
    b.cap0 = in0_cap_bclk(nby, G.tr);
    b.iss0pg = K.iss0pg;
    const int64_t cover = kw.il ? std::numeric_limits<int64_t>::max() : (perm ? 8 * int64_t(perm) : Nt_full);
    int64_t wsum = 0, wmax = 0;
    for (int64_t x = 0; x < nbx; ++x) {
        const int64_t n0 = nt0 + x * pcn, n1 = std::min(nt0 + std::min(Nt, (x + 1) * pcn), cover);
        const int64_t wd = std::max<int64_t>(0, n1 - n0);
        wsum += wd;
        wmax = std::max(wmax, wd);
    }
    b.A_ = G.tr ? c1_bclk(nbx) : r0_bclk(nbx);
    b.s1_link = double(Kt * wmax * w_tb);
    b.s1_tot = double(Kt * wsum * w_tb);
    b.s1_per = double(Kt * wmax * w_tb) * double(nbx);
    if (!G.tr && nby > 1) {
        b.s1_mc = double(nb_lo) * C::MC_COL_A +
                  double(Kt * pcn * w_tb) / 16384 * (C::MC_COL_PKT + C::MC_PKT_DEST * double(nby - 1 - 7));
    }
    // busy_lo (lower_bound's busy: nob kernel_busy + the grid's byte terms; g: pc_part's per-core busy cycles)
    const double g = pp->g;
    const int64_t nobm = G.nob, nobw = G.nobw;
    const double osc = kw.oscale;
    const double A_b = double(nobw * Mt * Kt) * b.atb, W_b = double(nobm * Kt * Nt * w_tb),
                 O_b = double(Mt * Nt * 2048) * osc;
    const bool din = io.din, dout = io.dout;
    const double gk = g * K.in0k;  // CAL2 (own statement: the sum below keeps its form)
    b.busy_lo = double(nob) * double(cores) * gk +
                K.kd * ((kw.l1b ? 0.0 : W_b) + (din ? A_b : 0.0) + (dout ? O_b : 0.0)) +
                K.kn * ((nbx > 1 ? A_b : 0.0) + (nby > 1 ? W_b : 0.0) + (din ? 0.0 : A_b) +
                                    (dout ? 0.0 : O_b) + (kw.l1b ? W_b : 0.0));
    b.busy_lo *= 1.0 - 1e-9;
    return b;
}

// One chunk shape's candidates, bounded lazily grid by grid. The order a chooser visits them is bounded_candidates'
// sort ((bound, place in candidates())); grids are expanded (their configurations bounded) in the order of their grid
// bound, and a configuration is released once no unexpanded grid can hold one that sorts before it.
struct ChunkState {
    struct Ent {
        double lb;
        uint32_t order, j;
        size_t g;  // the grid's index here
        Cfg cfg;
        // PSF: the clocked bound (with its clock) and the estimate, once computed: a later choose on the same chunk
        // shape (a larger bound) reads them instead of recomputing (deterministic: the same values)
        std::optional<std::pair<double, double>> lbc;
        std::optional<std::pair<double, Terms>> est;
        double est_act = 0.0;
        // P8: the closed form's own clocked bound, once at or above some threshold (it only needs to decide skips)
        double lbs = 0.0, lbs_act = -1.0;
        // PLAN1: a row-major output's floor (lb_rm0 at F_MAX, lb_rm_clk at its clock), once computed (NaN: not yet)
        double lbr0 = std::numeric_limits<double>::quiet_NaN(), lbrc = std::numeric_limits<double>::quiet_NaN();
    };
    int64_t Mt, Kt, Nt, Nt_full, nt0;
    std::string dtype, fid, dt_eff;  // dt_eff: the dtype the price uses (tb_name when none)
    Io io;
    uint32_t w_tb, budget;
    const CandKw* kw;
    ForceFilter ff;
    std::vector<int64_t> kdivs;
    std::vector<Grid> grids;  // in grids_of's order (NOB1: visited in bound order through at())
    std::vector<GridLB> glb;
    std::vector<double> gbc;                 // the clocked grid bound (NaN: not computed yet)
    std::vector<std::vector<Ent>> ents;      // per grid, by (lb, j); empty until expanded
    std::vector<char> expanded;
    std::vector<std::unique_ptr<LbGrid>> lbg;  // P7: per expanded grid, its bound terms
    double gb_min = std::numeric_limits<double>::infinity();
    std::optional<double> lb_min;
    bool sorted = false;
    // memo: the plan call's per-block bound parts (NOB1, pc_part); nullptr: computed here
    ChunkState(int64_t Mt_, int64_t Kt_, int64_t Nt_, const std::string& dtype_, const std::string& fid_, Io io_,
               std::pair<uint32_t, uint32_t> grid, uint32_t budget_, uint32_t w_tb_, int64_t Nt_full_, int64_t nt0_,
               const CandKw& kw_, PcMemo* memo = nullptr)
        : Mt(Mt_), Kt(Kt_), Nt(Nt_), Nt_full(Nt_full_ ? Nt_full_ : Nt_), nt0(nt0_), dtype(dtype_), fid(fid_), io(io_),
          w_tb(w_tb_), budget(budget_), kw(&kw_), ff(force_filter()), kdivs(divs(Kt_)) {
        grids = grids_of(Mt, Nt, grid, kw_);
        const uint32_t perm = kw_.out_px.empty() ? 0 : kw_.out_perm;
        dt_eff = dtype.empty() ? tb_name(w_tb) : dtype;
        const auto knots = clk::duty_k_knots_th(dt_eff, fid, kw_.th, false);
        std::vector<double> knot_k;
        for (double d : knots) {
            knot_k.push_back(d > 0 ? clk::duty_k_th_min(dt_eff, fid, d, kw_.th, false) : 0.0);
        }
        glb.reserve(grids.size());
        const LbConst lk(kw_);
        for (auto& G : grids) {
            glb.push_back(grid_lb(Mt, Kt, Nt, dt_eff, fid, io, w_tb, kw_, G, Nt_full, nt0, perm, kw_.dst16, kdivs, knots,
                                  knot_k, memo, lk));
            G.gb = glb.back().unclocked();
            gb_min = std::min(gb_min, G.gb);
        }
    }
    // NOB1 (DESIGN.md 2.110, planning time): the grids are visited in the order of their bound, (gb, place in grids_of)
    // (the former stable sort's order), produced lazily: a heap is built on the first use past gb_min (a split rejected
    // on its chunks' gb_min never orders them) and popped as far as a walk reaches (most stop after a few grids). A
    // grid's index g stays its place in grids_of; at(pos) is the grid at position pos of the order.
    std::vector<uint32_t> ord;                     // the order's positions popped so far
    std::vector<std::pair<double, uint32_t>> hp;  // the rest, a min-heap on (gb, index)
    static bool hp_after(const std::pair<double, uint32_t>& a, const std::pair<double, uint32_t>& b) { return a > b; }
    void sort_grids() {
        if (sorted) {
            return;
        }
        sorted = true;
        hp.resize(grids.size());
        for (size_t i = 0; i < grids.size(); ++i) {
            hp[i] = {grids[i].gb, uint32_t(i)};
        }
        std::make_heap(hp.begin(), hp.end(), hp_after);
        ord.reserve(std::min<size_t>(grids.size(), 64));
        gbc.assign(grids.size(), std::numeric_limits<double>::quiet_NaN());
        ents.resize(grids.size());
        expanded.assign(grids.size(), 0);
        lbg.resize(grids.size());
    }
    size_t at(size_t pos) {  // (pos < grids.size(); after sort_grids)
        while (ord.size() <= pos) {
            std::pop_heap(hp.begin(), hp.end(), hp_after);
            ord.push_back(hp.back().second);
            hp.pop_back();
        }
        return ord[pos];
    }
    double clocked_bound(size_t g) {
        if (std::isnan(gbc[g])) {
            gbc[g] = glb[g].clocked();
        }
        return gbc[g];
    }
    const std::vector<Ent>& expand(size_t g) {
        if (expanded[g]) {
            return ents[g];
        }
        expanded[g] = 1;
        std::vector<Cfg> cs;
        grid_cfgs(Mt, Kt, Nt, fid, w_tb, budget, *kw, grids[g], ff, kdivs, cs);
        auto& es = ents[g];
        // P7: an entry's cfg leaves out_px empty (full_cfg adds it: every configuration's is kw->out_px), and the
        // entries are built in the stable (lb, j) order from a sorted key list instead of sorting the entries
        std::vector<std::pair<double, uint32_t>> keys;
        keys.reserve(cs.size());
        for (uint32_t j = 0; j < cs.size(); ++j) {
            Cfg& c = cs[j];
            c.Nt_full = uint32_t(Nt_full);
            c.nt0 = uint32_t(nt0);
            c.out_perm = kw->out_px.empty() ? 0 : kw->out_perm;
            c.dst16 = kw->dst16;
            if (!lbg[g]) {
                lbg[g] = std::make_unique<LbGrid>(uint32_t(Mt), uint32_t(Kt), uint32_t(Nt), fid, full_cfg(c), io, w_tb,
                                                  dtype);
            }
            keys.emplace_back(lb_unclocked(*lbg[g], lb_cfg(*lbg[g], c)), j);
        }
        std::stable_sort(keys.begin(), keys.end(),
                         [](const std::pair<double, uint32_t>& a, const std::pair<double, uint32_t>& b) {
                             return a.first < b.first;
                         });
        es.reserve(keys.size());
        for (const auto& [lb, j] : keys) {
            es.push_back(Ent{lb, grids[g].order, j, g, std::move(cs[j])});
        }
        return es;
    }
    Cfg full_cfg(const Cfg& c) const {
        Cfg o = c;
        o.out_px = kw->out_px;
        return o;
    }
    // the least bound of all configurations (bounded_candidates' first); nullopt: none
    std::optional<double> min_lb() {
        if (!lb_min) {
            sort_grids();
            double m = std::numeric_limits<double>::infinity();
            bool any = false;
            for (size_t pos = 0; pos < grids.size() && grids[at(pos)].gb <= m; ++pos) {
                const auto& es = expand(at(pos));
                if (!es.empty()) {
                    any = true;
                    m = std::min(m, es.front().lb);
                }
            }
            if (!any) {
                return std::nullopt;
            }
            lb_min = m;
        }
        return lb_min;
    }
};

// A chooser's walk over a ChunkState in bound order (a k-way merge of the expanded grids' sorted configurations).
// A grid whose clocked bound is at or above the chooser's threshold when it comes up is passed over unexpanded: every
// configuration in it would be dropped (its lower_bound at or above the threshold), and dropping them changes neither
// what the chooser prices nor where it stops (the first configuration bounded at or above the threshold stops it; the
// next one does too). The threshold can rise (a tie-band pick with the better preference); then the passed grids
// whose clocked bound is now below it are merged back from the walk's position on.
struct Walk {
    struct Head {
        double lb;
        uint32_t order, j;
        size_t g, p;
    };
    ChunkState& st;
    size_t next = 0;
    std::vector<Head> heap;
    std::vector<size_t> passed;
    bool any = false;
    double last_lb = -std::numeric_limits<double>::infinity();
    uint32_t last_order = 0, last_j = 0;
    explicit Walk(ChunkState& s) : st(s) { st.sort_grids(); }
    static bool after(const Head& a, const Head& b) { return std::tie(a.lb, a.order, a.j) > std::tie(b.lb, b.order, b.j); }
    void push(size_t g, size_t p) {
        const auto& es = st.ents[g];
        if (p < es.size()) {
            heap.push_back(Head{es[p].lb, es[p].order, es[p].j, g, p});
            std::push_heap(heap.begin(), heap.end(), after);
        }
    }
    // the next configuration in bound order; nullptr past the last, or when every one not yet released is bounded at
    // or above thr
    const ChunkState::Ent* pop(double thr) {
        for (;;) {
            const double top = heap.empty() ? INF : heap.front().lb;
            const double ng = next < st.grids.size() ? st.grids[st.at(next)].gb : INF;
            if (std::min(top, ng) >= thr) {
                return nullptr;
            }
            if (next < st.grids.size() && ng <= top) {
                const size_t g = st.at(next++);
                if (st.clocked_bound(g) >= thr) {
                    passed.push_back(g);
                } else {
                    st.expand(g);
                    push(g, 0);
                }
                continue;
            }
            std::pop_heap(heap.begin(), heap.end(), after);
            const Head h = heap.back();
            heap.pop_back();
            push(h.g, h.p + 1);
            any = true;
            last_lb = h.lb;
            last_order = h.order;
            last_j = h.j;
            return &st.ents[h.g][h.p];
        }
    }
    void raised(double thr) {
        for (size_t i = 0; i < passed.size();) {
            const size_t g = passed[i];
            if (st.clocked_bound(g) < thr) {
                const auto& es = st.expand(g);
                size_t p = 0;  // its first configuration after the walk's position
                while (any && p < es.size() &&
                       std::tie(es[p].lb, es[p].order, es[p].j) <= std::tie(last_lb, last_order, last_j)) {
                    ++p;
                }
                push(g, p);
                passed.erase(passed.begin() + i);
            } else {
                ++i;
            }
        }
    }
};

std::optional<Choice> choose_state(ChunkState& st, std::optional<double> bound, double act_cyc) {
    std::optional<Choice> best;
    const double lim = bound.value_or(INF);
    const double tie = 1.0 + TIE;
    Walk wk(st);
    double thr = lim;
    for (;;) {
        const auto* e = wk.pop(thr);
        if (!e || e->lb >= thr) {
            break;
        }
        const auto& c = e->cfg;
        if (st.clocked_bound(e->g) >= thr) {
            continue;  // its lower_bound is at or above thr
        }
        auto* em = const_cast<ChunkState::Ent*>(e);
        if (st.lbg[e->g]->g.rm) {  // PLAN1: the row-major floor (a skip only; the walk's order is lb's)
            LbGrid& G = *st.lbg[e->g];
            if (std::isnan(em->lbr0)) {
                em->lbr0 = lb_rm0(G, lb_cfg(G, c), c);
            }
            if (em->lbr0 >= thr) {
                continue;
            }
            if (std::isnan(em->lbrc)) {
                em->lbrc = em->lbr0 < 0.0 ? em->lbr0 : lb_rm_clk(G, lb_cfg(G, c), c, em->lbr0);
            }
            if (em->lbrc >= thr) {
                continue;
            }
        }
        if (!em->lbc) {
            LbGrid& G = *st.lbg[e->g];
            em->lbc = lb_clocked(G, lb_cfg(G, c), c, e->lb);
        }
        const double lbc = em->lbc->first;
        if (lbc >= thr) {
            continue;
        }
        if (!em->est || em->est_act != act_cyc) {
            // P8 (DESIGN.md 2.39): the closed form's own bound (the first block, every block's compute, the sender
            // chains and slot loops at the all-reading rate, the writer's tail), clocked: an estimate it puts at or
            // above thr is not priced (it could not be picked)
            if (em->lbs_act != act_cyc || em->lbs < thr) {
                const Cfg fc = st.full_cfg(c);
                const BlkPre pre = blk_pre(uint32_t(st.Mt), uint32_t(st.Kt), uint32_t(st.Nt), st.w_tb, st.fid, fc, st.io,
                                           st.dtype);
                em->lbs = simple_lb_clocked(pre, st.w_tb, st.dtype, st.fid, fc, act_cyc, thr);
                em->lbs_act = act_cyc;
            }
            if (em->lbs >= thr) {
                continue;
            }
            // PRV-3 (DESIGN §2.42): no floor from the bound's clock (f_lo = 0). The clocked bound's clock is not a
            // lower bound on the estimate's (its activity is the bound's, at the bound's T), so as the solve's floor it
            // could clamp the estimate above its own fixed point: up to -0.8 % on 278 of 11.6 M release
            // configurations, and it carried a bound's error into the price (PRV-2). The estimate depends on no bound.
            em->est = estimate(uint32_t(st.Mt), uint32_t(st.Kt), uint32_t(st.Nt), st.dtype, st.fid, st.full_cfg(c), st.io,
                               st.w_tb, 0.0, act_cyc);
            em->est_act = act_cyc;
            // PLAN1: the row-major floor's skip is exact only if it never exceeds the estimate (debug builds)
            TT_ASSERT(!st.lbg[e->g]->g.rm || std::max(em->lbr0, em->lbrc) <= em->est->first * (1 + 1e-9),
                      "2D lb_rm above its estimate");
        }
        const auto& [t, tm] = *em->est;
        if (!best || t < best->t / tie || (t <= best->t * tie && pref(c, st.fid) > pref(best->cfg, st.fid))) {
            best = Choice{t, st.full_cfg(c), tm};
            const double nthr = best->t * tie;
            if (nthr > thr) {
                wk.raised(nthr);
            }
            thr = nthr;
        }
    }
    if (best && bound && best->t >= *bound) {
        return std::nullopt;
    }
    return best;
}

}  // namespace

// ISR-7d (_cost2d.out_write_loads): (busiest door's pages, (eject, pass-through) pages of every NoC link)
namespace {
// PSF step 1 (DESIGN.md 2.36): the loads are a function of small integers and the die's column map. The column map is
// interned once per thread (a geometry id: a short linear search over the maps this thread has seen), the key packed
// into two words, and the memo thread-local: no lock and no vector compare on the hot path.
struct OwKey {
    uint64_t a, b;
    bool operator==(const OwKey&) const = default;
};
struct OwHash {
    static uint64_t mix(uint64_t x) {  // splitmix64's finalizer: every key bit reaches the low (bucket) bits
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    size_t operator()(const OwKey& k) const noexcept { return size_t(mix(k.a ^ mix(k.b))); }
};
uint32_t geometry_id(const std::vector<int>& phys_x) {
    thread_local std::vector<std::vector<int>> seen;
    thread_local int last = -1;
    if (last >= 0 && seen[size_t(last)] == phys_x) {
        return uint32_t(last);
    }
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] == phys_x) {
            last = int(i);
            return uint32_t(i);
        }
    }
    seen.push_back(phys_x);
    last = int(seen.size() - 1);
    return uint32_t(last);
}
using OwVal = std::pair<int64_t, std::vector<std::pair<int64_t, int64_t>>>;
template <class V>
int64_t out_write_walk(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x, V&& link);
OwVal out_write_loads_uncached(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x);
// P7: what out_write_cycles / out_write_pages read of the loads: maxima over the links (order-free, so the same values
// without the sorted per-link list)
struct OwSum {
    int64_t door = 0, pages = 0;
    double cyc = 0.0;
};
const OwSum& out_write_sum(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x);
}  // namespace

const std::pair<int64_t, std::vector<std::pair<int64_t, int64_t>>>& out_write_loads(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x) {
    thread_local std::unordered_map<OwKey, OwVal, OwHash> cache;
    const uint64_t g = geometry_id(phys_x);
    // 16 bits each (tile counts < 65536): (Mt, Nt, pcm, pcn) and (nt0, Nt_out, perm, geometry id | tr)
    const OwKey key{uint64_t(Mt) | uint64_t(Nt) << 16 | uint64_t(pcm) << 32 | uint64_t(pcn) << 48,
                    uint64_t(nt0) | uint64_t(Nt_out) << 16 | uint64_t(perm) << 32 | (g << 1 | uint64_t(tr)) << 48};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    if ((Mt | Nt | pcm | pcn | nt0 | Nt_out | perm) >> 16 || g >= (1u << 15)) {
        throw std::invalid_argument("out_write_loads: a tile count above 65535");
    }
    return cache.emplace(key, out_write_loads_uncached(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x)).first->second;
}

namespace {
// PSF step 1: the same loads from dense arrays. A block's page counts per bank are the product of its rows' and columns'
// residues mod 8 (page m Nt_out + c); a route is a run of x hops on the source row and a run of y hops on the door's
// column (NoC0 +x then +y, NoC1 -y then -x, both on the torus), added to per-row / per-column cyclic difference arrays;
// its last hop ends at the door (an eject page), the others are pass-through. Integer counts: the same loads exactly.
template <class V>
int64_t out_write_walk(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x, V&& link) {
    constexpr int GX = noc::GX, GY = noc::GY;
    // [noc][dir 0 = x hop from (x, y), 1 = y hop from (x, y)]: per row y a difference array over x (x hops), per
    // column x one over y (y hops); eject counts per hop link
    std::array<std::array<int64_t, GY * (GX + 1)>, 2> dx{};
    std::array<std::array<int64_t, GX * (GY + 1)>, 2> dy{};
    std::array<std::array<int64_t, GX * GY>, 4> ejx{};  // [noc * 2 + dir][x * GY + y]
    std::array<int64_t, 16> door{};
    auto pm = [](int a, int m) { return ((a % m) + m) % m; };
    auto run_add = [](int64_t* d, int G, int a, int len, int64_t w) {  // cyclic run of len hops starting at a
        if (len <= 0) {
            return;
        }
        if (a + len <= G) {
            d[a] += w;
            d[a + len] -= w;
        } else {
            d[a] += w;
            d[G] -= w;
            d[0] += w;
            d[a + len - G] -= w;
        }
    };
    const uint32_t nbx = uint32_t(cdiv(Nt, pcn)), nby = uint32_t(cdiv(Mt, pcm));
    // P7: the rows' and columns' residues counted by residue class (page m Nt_out + c: (m mod 8) (Nt_out mod 8) mod 8;
    // a column block's strips counted per strip run), the columns once per block column: the same integer counts
    auto res_count = [](int64_t a, int64_t b) {  // how many of [a, b) lie in each residue class mod 8
        std::array<int64_t, 8> c{};
        const int64_t n = b > a ? b - a : 0;
        for (int64_t j = 0; j < 8; ++j) {
            c[size_t((a + j) % 8)] = n / 8 + (j < n % 8 ? 1 : 0);
        }
        return c;
    };
    std::vector<std::array<int64_t, 8>> colv(nbx);
    for (uint32_t bx = 0; bx < nbx; ++bx) {
        const int64_t lo = int64_t(nt0) + int64_t(bx) * pcn, hi = int64_t(nt0) + std::min<int64_t>(Nt, int64_t(bx + 1) * pcn);
        auto& cols = colv[bx];
        if (!perm) {
            cols = res_count(lo, hi);
        } else {
            cols = {};
            for (int64_t q = lo / perm; q * int64_t(perm) < hi; ++q) {
                const int64_t a = std::max<int64_t>(lo, q * perm), b = std::min<int64_t>(hi, (q + 1) * int64_t(perm));
                if (b > a) {
                    cols[size_t(q % 8)] += b - a;
                }
            }
        }
    }
    for (uint32_t by = 0; by < nby; ++by) {
        std::array<int64_t, 8> rows{};
        {
            const auto rc = res_count(int64_t(by) * pcm, std::min<int64_t>(Mt, int64_t(by + 1) * pcm));
            for (int64_t j = 0; j < 8; ++j) {
                rows[size_t((j * (int64_t(Nt_out) % 8)) % 8)] += rc[size_t(j)];
            }
        }
        for (uint32_t bx = 0; bx < nbx; ++bx) {
            const auto& cols = colv[bx];
            std::array<int64_t, 8> hist{};
            for (int r = 0; r < 8; ++r) {
                if (rows[r]) {
                    for (int c = 0; c < 8; ++c) {
                        hist[(r + c) % 8] += rows[r] * cols[c];
                    }
                }
            }
            const noc::XY src = tr ? noc::XY{phys_x.at(by), int(bx) + 2} : noc::XY{phys_x.at(bx), int(by) + 2};
            const int nc = tr ? 1 : ((bx == 0 || by == 0) ? 0 : 1);
            const auto& EP = nc == 0 ? noc::EP_NOC0 : noc::EP_NOC1;
            for (int b = 0; b < 8; ++b) {
                const int64_t h = hist[b];
                if (!h) {
                    continue;
                }
                const noc::XY d = EP[b];
                door[size_t(nc * 8 + b)] += h;
                const auto [sx, sy] = src;
                const auto [ex, ey] = d;
                if (nc == 0) {  // +x on row sy, then +y on column ex
                    const int lx = pm(ex - sx, GX), ly = pm(ey - sy, GY);
                    run_add(&dx[0][size_t(sy * (GX + 1))], GX, sx, lx, h);
                    run_add(&dy[0][size_t(ex * (GY + 1))], GY, sy, ly, h);
                    if (ly > 0) {
                        ejx[1][size_t(ex * GY + pm(ey - 1, GY))] += h;
                    } else if (lx > 0) {
                        ejx[0][size_t(pm(ex - 1, GX) * GY + sy)] += h;
                    }
                } else {  // -y on column sx, then -x on row ey: a run of hops from a node toward lower indices
                    const int ly = pm(sy - ey, GY), lx = pm(sx - ex, GX);
                    // the y hops leave nodes sy, sy - 1, .., ey + 1: the run starts at ey + 1
                    run_add(&dy[1][size_t(sx * (GY + 1))], GY, pm(ey + 1, GY), ly, h);
                    run_add(&dx[1][size_t(ey * (GX + 1))], GX, pm(ex + 1, GX), lx, h);
                    if (lx > 0) {
                        ejx[2][size_t(pm(ex + 1, GX) * GY + ey)] += h;
                    } else if (ly > 0) {
                        ejx[3][size_t(sx * GY + pm(ey + 1, GY))] += h;
                    }
                }
            }
        }
    }
    int64_t dmax = 0;
    for (const int64_t n : door) {
        dmax = std::max(dmax, n);
    }
    // per hop link its (eject, pass-through) pages
    for (int nc = 0; nc < 2; ++nc) {
        for (int y = 0; y < GY; ++y) {  // x hops from (x, y)
            int64_t run = 0;
            for (int x = 0; x < GX; ++x) {
                run += dx[nc][size_t(y * (GX + 1) + x)];
                if (run) {
                    const int64_t e = ejx[nc * 2][size_t(x * GY + y)];
                    const int nx = nc == 0 ? pm(x + 1, GX) : pm(x - 1, GX);
                    link(nc, x, y, nx, y, e, run - e);
                }
            }
        }
        for (int x = 0; x < GX; ++x) {  // y hops from (x, y)
            int64_t run = 0;
            for (int y = 0; y < GY; ++y) {
                run += dy[nc][size_t(x * (GY + 1) + y)];
                if (run) {
                    const int64_t e = ejx[nc * 2 + 1][size_t(x * GY + y)];
                    const int ny = nc == 0 ? pm(y + 1, GY) : pm(y - 1, GY);
                    link(nc, x, y, x, ny, e, run - e);
                }
            }
        }
    }
    return dmax;
}

OwVal out_write_loads_uncached(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x) {
    struct E {
        int nc, ax, ay, bx, by;
        int64_t e, p;
    };
    std::vector<E> es;
    OwVal v{0, {}};
    v.first = out_write_walk(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x,
                             [&](int nc, int ax, int ay, int bx, int by, int64_t e, int64_t p) {
                                 es.push_back({nc, ax, ay, bx, by, e, p});
                             });
    // Link order: noc, from node, to node
    std::sort(es.begin(), es.end(), [](const E& a, const E& b) {
        return std::tie(a.nc, a.ax, a.ay, a.bx, a.by) < std::tie(b.nc, b.ax, b.ay, b.bx, b.by);
    });
    for (const auto& e : es) {
        v.second.emplace_back(e.e, e.p);
    }
    return v;
}

const OwSum& out_write_sum(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x) {
    thread_local std::unordered_map<OwKey, OwSum, OwHash> cache;
    const uint64_t g = geometry_id(phys_x);
    const OwKey key{uint64_t(Mt) | uint64_t(Nt) << 16 | uint64_t(pcm) << 32 | uint64_t(pcn) << 48,
                    uint64_t(nt0) | uint64_t(Nt_out) << 16 | uint64_t(perm) << 32 | (g << 1 | uint64_t(tr)) << 48};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    if ((Mt | Nt | pcm | pcn | nt0 | Nt_out | perm) >> 16 || g >= (1u << 15)) {
        throw std::invalid_argument("out_write_loads: a tile count above 65535");
    }
    // a door-ended link's pass-through pages queue behind its eject pages' door time (_cost2d.out_write_cycles)
    // ISR-7d (DESIGN §2.25): output phase = max(busiest door x WR_DOOR_CYC, max over links of eject x WR_DOOR_CYC +
    // pass-through x WR_FLIT_CYC). SUMMED on a link: a writer's next pages wait for its previous ones (tt-metal's
    // barrier per subblock, one request queue). Checked on per-core stamps: gdn_out M=2048 43.2 vs 43.6 k cycles,
    // lm_head M=1024 69.1 vs 70.4 k (258161 / 257713).
    const double dc = C::WR_DOOR_CYC, fc = C::WR_FLIT_CYC;
    OwSum v;
    double mx = 0.0;
    int64_t pg = 0;
    bool any = false;
    v.door = out_write_walk(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x,
                            [&](int, int, int, int, int, int64_t e, int64_t p) {
                                const double c = double(e) * dc + double(p) * fc;
                                mx = any ? std::max(mx, c) : c;
                                pg = any ? std::max(pg, e + p) : e + p;
                                any = true;
                            });
    v.cyc = double(v.door) * dc;
    v.pages = v.door;
    if (any) {
        v.cyc = std::max(v.cyc, mx);
        v.pages = std::max(v.pages, pg);
    }
    return cache.emplace(key, v).first->second;
}
}  // namespace

int64_t out_write_pages(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x) {
    return out_write_sum(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x).pages;
}

// PRVB2 (DESIGN §2.45): every output page (row m, computed column c) goes from its writer (program_2d's core of block
// (by, bx): untransposed (phys_x[bx], by + 2), on NoC0 in row 0 and column 0, else NoC1; transposed (phys_x[by], bx + 2),
// NoC1) to its shard core: output column o = c, or with the in-place weight's permutation (c mod perm) x 8 + c / perm
// (AMM_OUT_PERM_WB), shard (m / mh, o / nw) on its core of the shard grid (out_sg_pack), physical (phys_x[cx], cy + 2).
// Routes in dimension order on the torus (NoC0 +x then +y, NoC1 -y then -x); a page is noc::wr_flits(page_bytes) flits
// on every link it crosses and into its core's ejection port (one flit a cycle each, noc::LINK_B). Pages are counted per
// (writer, shard core) pair and routed once. No constant: the max over links and ports of the flits.
double out_l1_link_cycles(uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out,
                          uint32_t perm, const std::vector<int>& phys_x, uint64_t out_sg, double page_bytes) {
    const uint32_t mh = uint32_t(out_sg & 0xffff), nw = uint32_t((out_sg >> 16) & 0xffff),
                   gw = uint32_t((out_sg >> 32) & 0xff);
    const bool cm = ((out_sg >> 40) & 1) != 0;
    if (!mh || !nw || !gw || !pcm || !pcn || phys_x.empty()) {
        return 0.0;
    }
    struct K {
        uint64_t a, b, c;
        bool operator==(const K&) const = default;
    };
    struct H {
        size_t operator()(const K& x) const noexcept {
            return size_t(OwHash::mix(x.a ^ OwHash::mix(x.b ^ OwHash::mix(x.c))));
        }
    };
    thread_local std::unordered_map<K, double, H> cache;
    const K key{uint64_t(Mt) | uint64_t(Nt) << 16 | uint64_t(pcm) << 32 | uint64_t(pcn) << 48,
                uint64_t(nt0) | uint64_t(Nt_out) << 16 | uint64_t(perm) << 32 |
                    (uint64_t(geometry_id(phys_x)) << 1 | uint64_t(tr)) << 48,
                out_sg ^ (uint64_t(page_bytes) << 42)};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    constexpr int GX = noc::GX, GY = noc::GY;
    const int64_t fl = int64_t(noc::wr_flits(page_bytes));
    const uint32_t ncb = (Nt_out + nw - 1) / nw;
    const size_t npx = phys_x.size();
    std::vector<int64_t> lk(size_t(4 * GX * GY), 0), ej(size_t(2 * GX * GY), 0);
    const uint32_t nbx = uint32_t(cdiv(Nt, pcn)), nby = uint32_t(cdiv(Mt, pcm));
    std::map<std::pair<int, int>, int64_t> pages;  // one writer's pages per shard core (physical)
    bool ok = true;
    for (uint32_t by = 0; by < nby && ok; ++by) {
        for (uint32_t bx = 0; bx < nbx && ok; ++bx) {
            const size_t wx = tr ? by : bx;
            if (wx >= npx) {
                ok = false;
                break;
            }
            pages.clear();
            const uint32_t m0 = by * pcm, m1 = std::min(Mt, m0 + pcm);
            const uint32_t c0 = nt0 + bx * pcn, c1 = nt0 + std::min(Nt, (bx + 1) * pcn);
            for (uint32_t c = c0; c < c1 && ok; ++c) {
                const uint32_t o = perm ? (c % perm) * 8 + c / perm : c;
                const uint32_t cb = o / nw;
                for (uint32_t rb = m0 / mh; rb * mh < m1; ++rb) {
                    const int64_t n = int64_t(std::min(m1, (rb + 1) * mh)) - int64_t(std::max(m0, rb * mh));
                    const uint32_t sidx = rb * ncb + cb;
                    const uint32_t cx = cm ? rb : sidx % gw, cy = cm ? cb : sidx / gw;
                    if (cx >= npx || int(cy) + 2 >= GY) {
                        ok = false;
                        break;
                    }
                    pages[{phys_x[cx], int(cy) + 2}] += n;
                }
            }
            const int sx = phys_x[wx], sy = int(tr ? bx : by) + 2;
            const int nc = tr ? 1 : ((bx == 0 || by == 0) ? 0 : 1);
            for (const auto& [d, n] : pages) {
                const int64_t w = n * fl;
                int X = sx, Y = sy;
                if (nc == 0) {
                    for (; X != d.first; X = (X + 1) % GX) {
                        lk[size_t((0 * GY + Y) * GX + X)] += w;
                    }
                    for (; Y != d.second; Y = (Y + 1) % GY) {
                        lk[size_t((1 * GY + Y) * GX + X)] += w;
                    }
                } else {
                    for (; Y != d.second; Y = (Y - 1 + GY) % GY) {
                        lk[size_t((3 * GY + Y) * GX + X)] += w;
                    }
                    for (; X != d.first; X = (X - 1 + GX) % GX) {
                        lk[size_t((2 * GY + Y) * GX + X)] += w;
                    }
                }
                ej[size_t((nc * GY + d.second) * GX + d.first)] += w;
            }
        }
    }
    double cyc = 0.0;
    if (ok) {
        const int64_t m = std::max(*std::max_element(lk.begin(), lk.end()), *std::max_element(ej.begin(), ej.end()));
        cyc = double(m) * noc::FLIT / noc::LINK_B;
    }
    return cache.emplace(key, cyc).first->second;
}

// R2D2 (DESIGN §2.56, R2D-1): the tt in0 senders read an L1-sharded input page by page from its shard cores (the
// TensorAccessor; one barrier a block). In0 sender by (the pcm tile rows by x pcm ..): untransposed at (phys_x[0],
// by + 2), reading on NoC1; transposed at (phys_x[by], 2), on NoC0 (mm2d_program: the in0 sender's NoC). K block k
// covers tiles k x ibw ..; tile (m, kk) lies in shard (m / mh, kk / kw) on its core of the shard grid (out_sg_pack:
// ROW_MAJOR shard s = rb x ncb + cb on core (s mod gw, s / gw), COL_MAJOR on core (rb, cb)), physical (phys_x[cx],
// cy + 2). A read's response travels from the shard core to the sender on the torus: NoC0 +x then +y; NoC1 +y then -x.
// The NoC1 y direction is the measured one (exabox 290798 / 290799, bs_rm_m1024 untransposed 4/6/8, in0 sender zones):
// the documented north-first order (-y, as out_l1_link_cycles' writes) puts 7 of the 8 senders' 64 KB on one link a
// block, 7392 flits, above the 6.3-6.6 k cycle period the device runs with no compute wait; +y gives 4224, the slow
// senders' steady 4.1-4.5 k block read (open: §4 R2D2-1). noc::wr_flits(page_bytes) flits on every link a response
// crosses, out of the shard core's injection port and into the sender's ejection port, one flit a cycle each
// (noc::LINK_B). All senders read a block at once (the tt sender reads block k + 1 as soon as its slot frees), so the
// block's reads take at least the busiest link's or port's flits. No constant. Cached per (geometry, shape, grid).
std::pair<double, double> in0_l1_link_cycles(uint32_t Mt, uint32_t Kt, uint32_t pcm, uint32_t ibw, bool tr,
                                             const std::vector<int>& phys_x, uint64_t in_sg, double page_bytes) {
    const uint32_t mh = uint32_t(in_sg & 0xffff), kw = uint32_t((in_sg >> 16) & 0xffff),
                   gw = uint32_t((in_sg >> 32) & 0xff);
    const bool cm = ((in_sg >> 40) & 1) != 0;
    if (!mh || !kw || !gw || !pcm || !ibw || phys_x.empty()) {
        return {0.0, 0.0};
    }
    struct K {
        uint64_t a, b;
        bool operator==(const K&) const = default;
    };
    struct H {
        size_t operator()(const K& x) const noexcept { return size_t(OwHash::mix(x.a ^ OwHash::mix(x.b))); }
    };
    thread_local std::unordered_map<K, std::pair<double, double>, H> cache;
    const K key{uint64_t(Mt) | uint64_t(Kt) << 16 | uint64_t(pcm) << 32 | uint64_t(ibw) << 48,
                (in_sg & ((uint64_t(1) << 42) - 1)) ^ (uint64_t(geometry_id(phys_x)) << 42) ^
                    (uint64_t(tr) << 63) ^ (uint64_t(page_bytes) << 43)};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    constexpr int GX = noc::GX, GY = noc::GY;
    const int64_t fl = int64_t(noc::wr_flits(page_bytes));
    const uint32_t ncb = (Kt + kw - 1) / kw, nby = (Mt + pcm - 1) / pcm, nb = (Kt + ibw - 1) / ibw;
    const size_t npx = phys_x.size();
    std::vector<int64_t> lk(size_t(4 * GX * GY), 0), pt(size_t(2 * GX * GY), 0);
    std::map<std::pair<int, int>, int64_t> pages;  // one sender's pages of one block per shard core (physical)
    double first = 0.0, later = 0.0;
    for (uint32_t k = 0; k < nb; ++k) {
        std::fill(lk.begin(), lk.end(), 0);
        std::fill(pt.begin(), pt.end(), 0);
        const uint32_t k0 = k * ibw, k1 = std::min(Kt, k0 + ibw);
        for (uint32_t by = 0; by < nby; ++by) {
            const size_t sxi = tr ? by : 0;
            if (sxi >= npx) {
                return cache.emplace(key, std::pair{0.0, 0.0}).first->second;
            }
            const int sx = phys_x[sxi], sy = tr ? 2 : int(by) + 2;
            const uint32_t m0 = by * pcm, m1 = std::min(Mt, m0 + pcm);
            pages.clear();
            for (uint32_t rb = m0 / mh; rb * mh < m1; ++rb) {
                const int64_t nm = int64_t(std::min(m1, (rb + 1) * mh)) - int64_t(std::max(m0, rb * mh));
                for (uint32_t cb = k0 / kw; cb * kw < k1; ++cb) {
                    const int64_t nk = int64_t(std::min(k1, (cb + 1) * kw)) - int64_t(std::max(k0, cb * kw));
                    const uint32_t sidx = rb * ncb + cb;
                    const uint32_t cx = cm ? rb : sidx % gw, cy = cm ? cb : sidx / gw;
                    if (cx >= npx || int(cy) + 2 >= GY) {
                        return cache.emplace(key, std::pair{0.0, 0.0}).first->second;
                    }
                    pages[{phys_x[cx], int(cy) + 2}] += nm * nk;
                }
            }
            for (const auto& [s, n] : pages) {
                const int64_t w = n * fl;
                int X = s.first, Y = s.second;
                if (X == sx && Y == sy) {
                    continue;  // the sender's own shard: a local read
                }
                pt[size_t((0 * GY + Y) * GX + X)] += w;  // the shard core's injection port
                if (tr) {  // NoC0: +x then +y
                    for (; X != sx; X = (X + 1) % GX) {
                        lk[size_t((0 * GY + Y) * GX + X)] += w;
                    }
                    for (; Y != sy; Y = (Y + 1) % GY) {
                        lk[size_t((1 * GY + Y) * GX + X)] += w;
                    }
                } else if (k == 0 && X == sx) {  // R2D5: block 0, NoC1 north (-y) along the sender column (no x leg)
                    for (; Y != sy; Y = (Y - 1 + GY) % GY) {
                        lk[size_t((1 * GY + Y) * GX + X)] += w;
                    }
                } else {  // NoC1: +y then -x (the measured direction of these responses; see the header)
                    for (; Y != sy; Y = (Y + 1) % GY) {
                        lk[size_t((3 * GY + Y) * GX + X)] += w;
                    }
                    for (; X != sx; X = (X - 1 + GX) % GX) {
                        lk[size_t((2 * GY + Y) * GX + X)] += w;
                    }
                }
                pt[size_t((1 * GY + sy) * GX + sx)] += w;  // the sender's ejection port
            }
        }
        const int64_t m = std::max(*std::max_element(lk.begin(), lk.end()), *std::max_element(pt.begin(), pt.end()));
        const double cyc = double(m) * noc::FLIT / noc::LINK_B;
        (k == 0 ? first : later) = std::max(k == 0 ? first : later, cyc);
    }
    return cache.emplace(key, std::pair{first, later}).first->second;
}

double out_write_cycles(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x, double page_bytes) {
    // noc::wr_door_legacy(): true unless debug hook WRDOOR=1 (_debug.py; read in noc.cpp): the held probe form
    // (WR_DOOR_PKT + WR_DOOR_FLIT per flit, PWR, DESIGN §2.33 round 16) is A / B only.
    if (noc::wr_door_legacy()) {  // N14 (the default; PWR held): 45.8 cycles per 2 KB page, scaled by page bytes
        return out_write_sum(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x).cyc * page_bytes / 2048.0;
    }
    // PWR (2.33 round 16): a door takes each page in wr_door_cyc(page); a link passes a page in its flits
    struct K {
        OwKey k;
        int64_t fl;
        bool operator==(const K&) const = default;
    };
    struct H {
        size_t operator()(const K& x) const noexcept { return OwHash{}(x.k) ^ size_t(OwHash::mix(uint64_t(x.fl))); }
    };
    thread_local std::unordered_map<K, double, H> cache;
    const uint64_t g = geometry_id(phys_x);
    const double fc = noc::wr_flits(page_bytes), dc = noc::wr_door_cyc(page_bytes);
    const K key{{uint64_t(Mt) | uint64_t(Nt) << 16 | uint64_t(pcm) << 32 | uint64_t(pcn) << 48,
                 uint64_t(nt0) | uint64_t(Nt_out) << 16 | uint64_t(perm) << 32 | (g << 1 | uint64_t(tr)) << 48},
                int64_t(fc)};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    double mx = 0.0;
    bool any = false;
    const int64_t door = out_write_walk(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x,
                                        [&](int, int, int, int, int, int64_t e, int64_t p) {
                                            const double c = double(e) * dc + double(p) * fc;
                                            mx = any ? std::max(mx, c) : c;
                                            any = true;
                                        });
    const double cyc = any ? std::max(double(door) * dc, mx) : double(door) * dc;
    return cache.emplace(key, cyc).first->second;
}

std::vector<Cfg> candidates(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& fid, uint32_t w_tb, std::pair<uint32_t, uint32_t> grid,
    uint32_t budget, const CandKw& kw) {
    std::vector<Cfg> out;
    const auto ff = force_filter();
    const auto kd = divs(Kt);
    for (const auto& G : grids_of(Mt, Nt, grid, kw)) {
        grid_cfgs(Mt, Kt, Nt, fid, w_tb, budget, kw, G, ff, kd, out);
    }
    return out;
}

std::optional<Choice> choose(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, uint32_t Nt_full, uint32_t nt0,
    std::optional<double> bound, double act_cyc, const CandKw& kw) {
    ChunkState st(Mt, Kt, Nt, dtype, fid, io, grid, budget, w_tb, Nt_full, nt0, kw);
    return choose_state(st, bound, act_cyc);
}

namespace {

std::optional<std::pair<double, std::vector<Chunk>>> plan_one(
    uint32_t K, uint32_t N, uint32_t M, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, std::optional<double> bound, double act_cyc,
    uint32_t m_mult, const CandKw& kw, PcMemo* pc_memo) {
    const int64_t Mt = cdiv(M, 32), Nt = cdiv(N, 32), Kt = K / 32;
    if (Mt % m_mult) {
        return std::nullopt;
    }
    using Key = std::tuple<int64_t, int64_t, int64_t>;
    // PSF step 2: one ChunkState per chunk shape, shared by its least bound (min_lb), its grid-bound floor (split
    // pruning) and every choose on it: its candidates bounded once, lazily, in bound order
    std::map<Key, std::unique_ptr<ChunkState>> states;
    auto state = [&](int64_t mt, int64_t nt, int64_t n0) -> ChunkState& {
        auto& p = states[Key{mt, nt, n0}];
        if (!p) {
            p = std::make_unique<ChunkState>(mt, Kt, nt, dtype, fid, io, grid, budget, w_tb, Nt, n0, kw, pc_memo);
        }
        return *p;
    };
    std::map<Key, std::optional<Choice>> memo;
    std::map<Key, std::optional<double>> memo_b;
    // PLAN2 (DESIGN.md 2.118): choose_state results computed ahead on the planner's threads, keyed by the chunk and the
    // exact bound (choose_state is a function of the chunk's state, the bound and act_cyc: its cached per-entry values
    // are the same whenever they are computed), filled by the uneven splits' speculation below
    struct SpecKey {
        Key k;
        bool has;
        double b;
        bool operator<(const SpecKey& o) const { return std::tie(k, has, b) < std::tie(o.k, o.has, o.b); }
    };
    bool spec_on = false;
    std::mutex spec_mu;
    std::map<SpecKey, std::optional<Choice>> spec_res;
    auto pick = [&](int64_t mt, int64_t nt, int64_t n0, std::optional<double> b) -> std::optional<Choice> {
        const Key key{mt, nt, n0};
        auto it = memo.find(key);
        bool redo = it == memo.end();
        if (!redo && !it->second.has_value()) {
            const auto& mb = memo_b[key];
            redo = mb.has_value() && (!b.has_value() || *b > *mb);
        }
        if (redo) {
            std::optional<std::optional<Choice>> pre;  // PLAN2: computed ahead (spec below), the same (chunk, bound)
            if (spec_on) {
                std::lock_guard<std::mutex> g(spec_mu);
                if (auto sit = spec_res.find(SpecKey{key, b.has_value(), b ? *b : 0.0}); sit != spec_res.end()) {
                    pre = sit->second;
                }
            }
            memo[key] = pre ? std::move(*pre) : choose_state(state(mt, nt, n0), b, act_cyc);
            memo_b[key] = b;
        }
        return memo[key];
    };
    std::map<std::pair<int64_t, int64_t>, bool> feas;
    auto feasible = [&](int64_t mt, int64_t nt) {
        auto it = feas.find({mt, nt});
        if (it != feas.end()) {
            return it->second;
        }
        // (any configuration: candidates() non-empty)
        const auto ff = force_filter();
        const auto kd = divs(Kt);
        std::vector<Cfg> one;
        for (const auto& G : grids_of(mt, nt, grid, kw)) {
            grid_cfgs(mt, Kt, nt, fid, w_tb, budget, kw, G, ff, kd, one, true);
            if (!one.empty()) {
                break;
            }
        }
        return feas[{mt, nt}] = !one.empty();
    };
    std::map<Key, double> lbmin;
    auto min_lb = [&](int64_t mt, int64_t nt, int64_t n0) {
        const Key key{mt, nt, n0};
        auto it = lbmin.find(key);
        if (it != lbmin.end()) {
            return it->second;
        }
        const auto m = state(mt, nt, n0).min_lb();
        if (!m) {
            throw std::out_of_range("cost2d: a feasible chunk without candidates");
        }
        return lbmin[key] = *m;
    };
    // a floor of min_lb from the grid bounds alone (no configuration bounded)
    auto min_gb = [&](int64_t mt, int64_t nt, int64_t n0) {
        const Key key{mt, nt, n0};
        if (auto it = lbmin.find(key); it != lbmin.end()) {
            return it->second;
        }
        return state(mt, nt, n0).gb_min;
    };
    std::optional<std::pair<double, std::vector<Chunk>>> best;
    using Part = std::vector<std::pair<int64_t, int64_t>>;
    // (cap_at: PLAN2's deferred splits run with the cap they would have had, below)
    auto try_split = [&](const Part& mch, const Part& nch, std::optional<double> cap_at = std::nullopt) {
        std::vector<std::array<int64_t, 4>> chunks;
        for (const auto& [m0, mt] : mch) {
            for (const auto& [n0, nt] : nch) {
                chunks.push_back({m0, mt, n0, nt});
            }
        }
        const std::optional<double> cap = cap_at ? cap_at : (best ? std::optional<double>(best->first) : bound);
        if (cap) {  // PSF step 2: the grid bounds' floor first (<= every min_lb: the same rejection, nothing bounded)
            double lo = 0;
            for (const auto& c : chunks) {
                lo += min_gb(c[1], c[3], c[2]);
            }
            if (lo >= *cap) {
                return false;
            }
        }
        std::vector<double> rest;
        for (const auto& c : chunks) {
            rest.push_back(min_lb(c[1], c[3], c[2]));
        }
        double srest = 0;
        for (double v : rest) {
            srest += v;
        }
        if (cap && srest >= *cap) {
            return false;
        }
        double tot = 0.0;
        std::vector<Chunk> cfgs;
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto& [m0, mt, n0, nt] = chunks[i];
            std::optional<double> lim;
            if (cap) {
                double s = 0;
                for (size_t j = i + 1; j < rest.size(); ++j) {
                    s += rest[j];
                }
                lim = *cap - tot - s;
            }
            const auto r = pick(mt, nt, n0, lim);
            if (!r) {
                return true;
            }
            tot += r->t;
            Chunk ch;
            ch.cfg = r->cfg;
            ch.mt0 = m0;
            ch.nt0 = n0;
            ch.Mt = mt;
            ch.Nt = nt;
            ch.t_us = r->t;
            ch.terms = r->terms;
            cfgs.push_back(ch);
        }
        if (!best || tot < best->first) {
            best = std::make_pair(tot, cfgs);
        }
        return true;
    };
    // Chunking (DESIGN §2.4): for 1-4 N chunks, the fewest even M chunks (up to 8) where every chunk has a config
    // that fits L1; each chunk is its own program, so a split's price is the SUM of its chunks' prices.
    // PLAN2 (DESIGN.md 2.118): the splits are listed first (feasibility only) and tried in the same order as before
    std::vector<std::pair<Part, Part>> splits;
    std::vector<std::pair<int64_t, std::pair<Part, Part>>> fewest;
    for (int64_t nn = 1; nn <= ((kw.one_chunk || kw.ochunk) ? 1 : 4); ++nn) {  // (GCL4 C8: one N part)
        const int64_t Ntc = cdiv(Nt, nn);
        if (nn > 1 && cdiv(Nt, Ntc) != nn) {
            continue;
        }
        if (kw.pair && Ntc % 2) {
            continue;
        }
        for (int64_t nm = 1; nm <= (kw.one_chunk ? 1 : 8); ++nm) {
            int64_t Mtc = cdiv(Mt, nm);
            Mtc = cdiv(Mtc, m_mult) * m_mult;
            if (nm > 1 && cdiv(Mt, Mtc) != nm) {
                continue;
            }
            Part mch, nch;
            for (int64_t m0 = 0; m0 < Mt; m0 += Mtc) {
                mch.emplace_back(m0, std::min(Mtc, Mt - m0));
            }
            for (int64_t n0 = 0; n0 < Nt; n0 += Ntc) {
                nch.emplace_back(n0, std::min(Ntc, Nt - n0));
            }
            bool ok = true;
            for (const auto& [a, mt] : mch) {
                for (const auto& [b, nt] : nch) {
                    ok = ok && feasible(mt, nt);
                }
            }
            if (!ok) {
                continue;
            }
            fewest.push_back({nn, {mch, nch}});
            splits.emplace_back(mch, nch);
            break;
        }
        if (kw.one_chunk) {  // GCL3: the one-chunk plan only (nn = nm = 1), no uneven split
            break;
        }
    }
    const size_t n_fewest = splits.size();
    // UNEVEN_SPLIT = 1 (AMM_2D_UNEVEN=M): two-way uneven M splits
    // (on whole grid rows of g >= 6 rows, the first part within [1/4, 3/4] of M; measured -0.2..-8.3 % on 5 points,
    // DESIGN §2.4 Chunking. The bounds 6 and 1/4: a search-space limit, PROVENANCE UNKNOWN)
    auto parts = [&](int64_t total, int64_t gmax, int64_t mult) {
        std::set<int64_t> out;
        for (int64_t g = 6; g <= gmax; ++g) {
            for (int64_t p = 1; p <= total / g; ++p) {
                const int64_t a = g * p;
                if (total / 4 <= a && a <= total - total / 4 && a < total && a % mult == 0 && (total - a) % mult == 0) {
                    out.insert(a);
                }
            }
        }
        return std::vector<int64_t>(out.begin(), out.end());
    };
    if (!kw.one_chunk) {
        for (const auto& [nn, mn] : fewest) {
            const auto& [mch0, nch0] = mn;
            if (mch0.size() <= 2 && nn <= 2) {
                for (int64_t a : parts(Mt, grid.second, m_mult)) {
                    const Part mch{{0, a}, {a, Mt - a}};
                    bool ok = true;
                    for (const auto& [x, mt] : mch) {
                        for (const auto& [y, nt] : nch0) {
                            ok = ok && feasible(mt, nt);
                        }
                    }
                    if (ok) {
                        splits.emplace_back(mch, nch0);
                    }
                }
            }
        }
    }
    // PLAN2 (DESIGN.md 2.118): a split is deferred when, with a best set, its chunks' clocked floors (each the least
    // clocked grid bound of its shape: no configuration of that shape prices below it) add up to the best or more:
    // try_split would change no best (a chunk without a plan, or a total >= the best). Its only other effects are on
    // its own chunk shapes' pick memo and min_lb cache entries, so it runs later, with the cap it had, only when a later
    // split reads one of them (just before that split, deferred splits in their order, each after the earlier ones
    // sharing its shapes): every split reads the same memo state as before; one never read never runs
    std::vector<std::vector<Key>> skeys(splits.size());
    for (size_t j = 0; j < splits.size(); ++j) {
        for (const auto& [m0, mt] : splits[j].first) {
            for (const auto& [n0, nt] : splits[j].second) {
                skeys[j].push_back(Key{mt, nt, n0});
            }
        }
    }
    auto floor_proof = [&](size_t j) {
        if (!best) {
            return false;
        }
        double lo = 0.0;
        for (const auto& k : skeys[j]) {
            ChunkState& st = state(std::get<0>(k), std::get<1>(k), std::get<2>(k));
            st.sort_grids();
            double m = INF;
            for (size_t pos = 0; pos < st.grids.size(); ++pos) {  // (in gb order; a clocked bound is >= its gb)
                const size_t g = st.at(pos);
                if (st.grids[g].gb >= m) {
                    break;
                }
                m = std::min(m, st.clocked_bound(g));
            }
            lo += m;
            if (lo >= best->first) {
                return true;
            }
        }
        return false;
    };
    std::vector<std::pair<size_t, double>> deferred;  // (split, its cap), in split order
    std::vector<char> pending(splits.size(), 0);
    std::function<void(const std::vector<Key>&, size_t)> ensure = [&](const std::vector<Key>& ks, size_t before) {
        for (const auto& [d, cap_d] : deferred) {
            if (d >= before) {
                break;
            }
            if (!pending[d]) {
                continue;
            }
            bool hit = false;
            for (const auto& k : skeys[d]) {
                hit = hit || std::find(ks.begin(), ks.end(), k) != ks.end();
            }
            if (hit) {
                pending[d] = 0;
                ensure(skeys[d], d);
                try_split(splits[d].first, splits[d].second, cap_d);
            }
        }
    };
    auto run_split = [&](size_t j) {
        if (floor_proof(j)) {
            deferred.emplace_back(j, best->first);
            pending[j] = 1;
            return;
        }
        ensure(skeys[j], j);
        try_split(splits[j].first, splits[j].second);
    };
    for (size_t i = 0; i < n_fewest; ++i) {
        run_split(i);
    }
    // PLAN2 (DESIGN.md 2.118): the uneven splits' chooses computed ahead. Each split's chain is replayed on the
    // planner's threads as try_split would run it if the cap stayed where the fewest splits left it (no uneven split
    // improving the best, the usual case): its chunks' least bounds, then each chunk's choose at the bound try_split
    // would give it (the same expression in the same order). The results go to spec_res by (chunk, exact bound); the
    // splits are then tried in order as before and pick takes a result from there only when its bound is that exact
    // value (a different cap or a memo hit only means a miss: pick computes it). Each thread works on chunk states of
    // its own (a ChunkState caches as it chooses) with a PcMemo of its own.
    const size_t n_uneven = splits.size() - n_fewest;
    if (n_uneven > 1 && plan_pool::plan_threads() > 1) {
        const std::optional<double> cap0 = best ? std::optional<double>(best->first) : bound;
        struct Own {
            PcMemo pcm;
            std::map<Key, std::unique_ptr<ChunkState>> st;
        };
        std::mutex own_mu;
        std::map<std::thread::id, std::unique_ptr<Own>> owns;
        // each chain's total where it priced every chunk (a split that would set the best), INF otherwise; a chain's
        // cap is the least of cap0 and the totals of the earlier chains done by then (the cap try_split will see when
        // those predictions hold)
        std::vector<std::atomic<double>> tots(n_uneven);
        std::vector<std::atomic<char>> tdone(n_uneven);
        for (size_t j = 0; j < n_uneven; ++j) {
            tots[j].store(INF);
            tdone[j].store(0);
        }
        auto own_state = [&](Own& o, int64_t mt, int64_t nt, int64_t n0) -> ChunkState& {
            auto& q = o.st[Key{mt, nt, n0}];
            if (!q) {
                q = std::make_unique<ChunkState>(mt, Kt, nt, dtype, fid, io, grid, budget, w_tb, Nt, n0, kw, &o.pcm);
            }
            return *q;
        };
        auto chain = [&](size_t j) -> char {
            struct Done {
                std::vector<std::atomic<char>>& d;
                size_t j;
                ~Done() { d[j].store(1); }
            } done_{tdone, j};
            std::optional<double> cap = cap0;
            for (size_t i = 0; i < j; ++i) {
                if (tdone[i].load()) {
                    const double t = tots[i].load();
                    if (t < INF && (!cap || t < *cap)) {
                        cap = t;
                    }
                }
            }
            Own* o = nullptr;
            {
                std::lock_guard<std::mutex> g(own_mu);
                auto& q = owns[std::this_thread::get_id()];
                if (!q) {
                    q = std::make_unique<Own>();
                }
                o = q.get();
            }
            const auto& [mch, nch] = splits[n_fewest + j];
            std::vector<std::array<int64_t, 4>> chunks;
            for (const auto& [m0, mt] : mch) {
                for (const auto& [n0, nt] : nch) {
                    chunks.push_back({m0, mt, n0, nt});
                }
            }
            std::vector<double> rest;
            for (const auto& c : chunks) {
                const auto m = own_state(*o, c[1], c[3], c[2]).min_lb();
                if (!m) {
                    return 0;
                }
                rest.push_back(*m);
            }
            double srest = 0;
            for (double v : rest) {
                srest += v;
            }
            if (cap && srest >= *cap) {
                return 0;
            }
            double tot = 0.0;
            for (size_t i = 0; i < chunks.size(); ++i) {
                const auto& [m0, mt, n0, nt] = chunks[i];
                std::optional<double> lim;
                if (cap) {
                    double sm = 0;
                    for (size_t k = i + 1; k < rest.size(); ++k) {
                        sm += rest[k];
                    }
                    lim = *cap - tot - sm;
                }
                const SpecKey sk{Key{mt, nt, n0}, lim.has_value(), lim ? *lim : 0.0};
                std::optional<std::optional<Choice>> have;
                {
                    std::lock_guard<std::mutex> g(spec_mu);
                    if (auto it = spec_res.find(sk); it != spec_res.end()) {
                        have = it->second;
                    }
                }
                if (!have) {
                    have = choose_state(own_state(*o, mt, nt, n0), lim, act_cyc);
                    std::lock_guard<std::mutex> g(spec_mu);
                    spec_res.emplace(sk, *have);
                }
                if (!*have) {
                    return 0;
                }
                tot += (*have)->t;
            }
            if (!cap || tot < *cap) {
                tots[j].store(tot);
            }
            return 0;
        };
        spec_on = true;
        plan_pool::Ahead<char> ahead(
            n_uneven, [&](size_t j) { return chain(j); }, [](size_t) { return 0.0; }, [](char) { return INF; }, INF,
            1.0 + TIE);
        for (size_t j = 0; j < n_uneven; ++j) {
            // (this split's chain done on a worker, or left: try_split then reads its chooses or computes them)
            (void)ahead.wait_or_skip(j);
            run_split(n_fewest + j);
        }
        ahead.finish();
    } else {
        for (size_t j = 0; j < n_uneven; ++j) {
            run_split(n_fewest + j);
        }
    }
    return best;
}

}  // namespace

std::optional<std::pair<double, std::vector<Chunk>>> plan(
    uint32_t K, uint32_t N, uint32_t M, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, std::optional<double> bound, double act_cyc,
    uint32_t m_mult, CandKw kw) {
    const uint32_t nob = kw.nob, nobw = kw.nobw;
    kw.nob = 1;
    kw.nobw = 1;
    kw.nob_min = 1;
    PcMemo memo;  // NOB1: the per-block bound parts, shared by both passes (they differ in nob / nobw / nob_min only)
    auto best = plan_one(K, N, M, dtype, fid, io, grid, budget, w_tb, bound, act_cyc, m_mult, kw, &memo);
    // NOB1 (DESIGN.md 2.110): the nob pass only where the clock is not power-bound: every chunk of the nob-1 best priced at
    // the firmware floor F_MIN (the 75 W Galaxy), or a pinned clock. There the clock cannot drop for nob's extra traffic
    // (the weight read nobm x, the activation nobw x), so its priced gain is a time gain (Galaxy 300297: new/old
    // 0.896-0.991). Above the floor (QB2's TDP-bound clock) the comparison rides on the power model, which misses these
    // shapes' nob-1 plans (priced 0.91-0.96 GHz, run 0.95-1.17) while it prices the nob plans' clock right: QB2 300296
    // measured every priced nob gain (2-4 %) as a sustained loss of 0-19 % (§4 NOB1-1).
    // (debug hook 2D_NOB set: the pass runs wherever the hook offers nob, for A / B on a TDP-bound die)
    auto power_free = [&](const std::vector<Chunk>& ch) {
        if (clk::flat_pin() || debug::get("2D_NOB")) {
            return true;
        }
        for (const auto& c : ch) {
            if (!(c.terms.f <= clk::F_MIN + 1e-9)) {
                return false;
            }
        }
        return true;
    };
    if ((nob > 1 || nobw > 1) && best && power_free(best->second)) {
        if (best->second.size() > 1) {
            CandKw k2 = kw;
            k2.nob = nob;
            k2.nobw = nobw;
            k2.nob_min = 2;
            auto r = plan_one(K, N, M, dtype, fid, io, grid, budget, w_tb, best->first, act_cyc, m_mult, k2, &memo);
            if (r && r->first < best->first) {
                best = r;
            }
        }
    }
    return best;
}

}  // namespace ttnn::experimental::prim::automatmul::cost2d

namespace ttnn::experimental::prim::automatmul::cost2d {

// NWT-3: the busiest NoC link of the batched mode's L1-to-L1 streams, in flits (= cycles: a link, an NIU injection
// port or an ejection port moves one flit per AICLK; Spec: NOC-1). Every page's packet is counted on every link of
// its dimension-order route (noc::route's rule: NoC0 east then south, NoC1 north then west, on the 17 x 12 torus;
// Spec: ISA RoutingPaths.md): the weight's responses bank -> core (the in1 RISC's NoC; with SPLIT the odd tiles
// h pcn + w of a block on the in0 RISC's), the activation's responses bank -> core (the in0 RISC's NoC), the output's
// writes core -> bank (the in1 RISC's NoC). n0: the in0 RISC's NoC (1 as built, 0 with BL1_N0; the in1 RISC has the
// other). Pages rotate over the L1 banks by page id (page p in bank p mod nbanks), each bank on the core the
// allocator's shuffled map names (WeightLayout::l1_bank_core); core (x, y) at NoC (phys_x[x], y + 2) (HRV); program
// core i at logical (i mod gx, i / gx), or at cores[i] (INPLACE: the shard cores). Response packets carry
// noc::flits(page) flits, writes noc::wr_flits(page). Streams that are not L1-interleaved add nothing (0 when the map is
// unknown). A bound: the busiest link carries its flits back to back at best (DESIGN 2.43 NWT-3).
// PV (DESIGN 2.43 PV, NWT-3b): RD1_L1 (a measured ~10 B per cycle per NoC1 L1 reader) is gone: it was this bound. The
// measured readers (PV 4:8:8, QKt, B4) sit on grid rows, and NoC1 brings every response into the reader's row first
// (Y then X), so the row's westbound links carry the responses of every reader of the row (PV: 1221 flits on one link
// vs the reader's own 264; measured 1572 cycles). A reader's own rate is its ejection port's, one flit per cycle.
// L1SAT (DESIGN 2.43 L1SAT): the fitted L1_SAT (590 B per cycle per NoC, one B384 point) is gone. It was the busiest
// links' wormhole occupancy (l1_wormhole below): a packet waiting downstream holds the links its worm spans, so the
// busiest link carries its flits plus those holds; the core-count scan's 390-600 B per cycle is that bound's spread
// over 32-96 readers (priced 0.79-0.90 of the measured span).

// PV (DESIGN 2.43 PV): the batched program's launch. It is three kernels on one core set, the shape of DM s6's
// variant A and of BANDS, not program_2d's seven kernels on five core groups (period()'s floor B, 3.23 us + 0.0384 us per
// core, which sat above every P V and Q K^T price: their variants tied at it). Its period: the span from the kernel
// start + the launch gap T_LAUNCH_CYC (BSM stamps: the last core's end -> the next program's kernels), never below the
// empty three-kernel program's traced period with ncb CBs (BSM's measured points, cost::launch_floor's law).
static double batched_period(double span_cyc, double fk, uint32_t cores, uint32_t ncb) {
    namespace B = cost::C;
    const double n = double(cores);
    auto pw = [&](const std::array<double, 3>& y) {
        return n <= B::DISP_N[1] ? y[0] + (y[1] - y[0]) * (n - B::DISP_N[0]) / (B::DISP_N[1] - B::DISP_N[0])
                                 : y[1] + (y[2] - y[1]) * (n - B::DISP_N[1]) / (B::DISP_N[2] - B::DISP_N[1]);
    };
    const double floor_meas = pw(B::DISP_E) + double(ncb) * pw(B::DISP_CB) - B::REPLAY_US / 10.0;
    // (PIN-1, DESIGN 2.48: the floor is RISC work measured at 1.35 GHz, scaled to the call's clock as period() does)
    const double floor = noc::pin1_enabled() ? noc::at_clock_us(floor_meas, 0.0, fk / 1e3) : floor_meas;
    return std::max(floor, (span_cyc + B::T_LAUNCH_CYC) / fk);
}

struct L1Links {
    double rd = 0.0, wr = 0.0, all = 0.0;  // the busiest link: the reads alone, the output writes alone, both
    double wh = -1.0;  // L1SAT: the wormhole occupancy bound of every stream together (cycles; l1_wormhole), lazily
    struct Flow {
        int noc, sx, sy, dx, dy, fl;
        double c;
    };
    std::vector<Flow> flows;  // L1SAT: every (noc, source, destination, packet flits) with its packets
};
// L1SAT (DESIGN 2.43 L1SAT): the wormhole occupancy bound of a set of packet flows on the die's two NoCs (it replaces
// the fitted L1_SAT). Wormhole switching holds a channel for a packet until its tail has passed, so a packet that waits
// for the next channel of its route holds this one meanwhile: channel i is busy F + W(i+1) per packet (the
// channel-holding recursion of wormhole networks, to first order: the next channel's wait only), W the M/D/1 residual
// of the next channel's packets, rho / (1 - rho) x its mean packet flits / 2 with rho = its flits / T (the ejection
// port is the route's last channel). The program can be no shorter than its busiest channel's occupancy:
// T = max_l occ_l(T), the fixed point from the plain link load up. flows: (noc, src, dst, flits, packets). Offline
// (DESIGN 2.43 L1SAT): measured / bound 0.79-1.10 over the 12 link-bound probes of 286127 / 289046 / 289292 / 290512
// (tt-metal's own reuse program modelled as it places and routes included); the plain busiest link is 1.2-2.7x short.
// (PLAN2: cancel, when given and set, ends it early with NaN: a bound priced ahead that is no longer wanted)
static double l1_wormhole(const std::vector<L1Links::Flow>& flows, const std::atomic<bool>* cancel = nullptr) {
    constexpr int NX = noc::GX, NY = noc::GY;
    auto lid = [](int nc, int kind, int x, int y) { return ((nc * 4 + kind) * NY + y) * NX + x; };
    const size_t NL = size_t(2 * 4 * NX * NY);
    std::vector<int> pl;           // every flow's links, concatenated
    std::vector<size_t> po{0};     // per flow: its first link in pl
    std::vector<double> pc, pf;    // per flow: packets, flits per packet
    std::vector<double> load(NL, 0.0), npk(NL, 0.0);
    pl.reserve(flows.size() * 16);
    for (const auto& fw : flows) {
        const int nc = fw.noc, sx = fw.sx, sy = fw.sy, dx = fw.dx, dy = fw.dy, fl = fw.fl;
        const double c = fw.c;
        int x = sx, y = sy;
        pl.push_back(lid(nc, 2, x, y));
        if (nc == 0) {
            while (x != dx) { pl.push_back(lid(0, 0, x, y)); x = (x + 1) % NX; }
            while (y != dy) { pl.push_back(lid(0, 1, x, y)); y = (y + 1) % NY; }
        } else {
            while (y != dy) { pl.push_back(lid(1, 1, x, y)); y = (y + NY - 1) % NY; }
            while (x != dx) { pl.push_back(lid(1, 0, x, y)); x = (x + NX - 1) % NX; }
        }
        pl.push_back(lid(nc, 3, x, y));
        for (size_t j = po.back(); j < pl.size(); ++j) {
            load[size_t(pl[j])] += c * fl;
            npk[size_t(pl[j])] += c;
        }
        po.push_back(pl.size());
        pc.push_back(c);
        pf.push_back(double(fl));
    }
    double T = *std::max_element(load.begin(), load.end());
    if (T <= 0.0) {
        return 0.0;
    }
    std::vector<double> occ(NL), w(NL);
    for (int it = 0; it < 40; ++it) {
        if (cancel != nullptr && cancel->load(std::memory_order_relaxed)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        for (size_t l = 0; l < NL; ++l) {
            const double rho = std::min(0.98, load[l] / T);
            w[l] = npk[l] > 0.0 ? rho / (1.0 - rho) * (load[l] / npk[l]) / 2.0 : 0.0;
        }
        std::fill(occ.begin(), occ.end(), 0.0);
        for (size_t f = 0; f + 1 < po.size(); ++f) {
            const size_t a = po[f], e = po[f + 1];
            const size_t span = 1;  // (the next link's wait: the channel-holding recursion's first order)
            // the waits of the next span links, a sliding window from the route's end back
            double win = 0.0;
            for (size_t j = e; j-- > a;) {
                occ[size_t(pl[j])] += pc[f] * (pf[f] + win);
                win += w[size_t(pl[j])];
                if (j + span < e) {
                    win -= w[size_t(pl[j + span])];
                }
            }
        }
        const double Tn = *std::max_element(occ.begin(), occ.end());
        if (std::abs(Tn - T) < 2e-3 * T) {  // (0.2 %: well inside the bound's own accuracy)
            T = Tn;
            break;
        }
        T = 0.5 * T + 0.5 * Tn;
    }
    return T;
}
static L1Links l1_link_flits(const CandKw& kw, int64_t Mt, int64_t Kt, int64_t Nt, int64_t B, int64_t pcn, int64_t G,
                     int64_t ibw, bool w_l1i, bool in_l1i, bool out_l1i, bool split, bool trb, double w_tb, double atb,
                     double ocb, int n0, bool on_shards, int64_t gy = 0, bool diag = false, bool strd = false) {
    if (!kw.l1_bank_core || kw.l1_bank_core->empty() || !kw.gx) {
        return {};
    }
    constexpr int NX = noc::GX, NY = noc::GY;
    const auto& bank = *kw.l1_bank_core;
    // PV (user 2026-12-17: planning independent of the die's harvest pattern): the logical columns on the unharvested
    // Tensix columns 1-7, 10-16 in order (the DRAM columns 0 and 9 skipped), not the die's phys_x. A harvested column
    // shifts the cores east of it by one column; the row / column sharing this bound prices is the same.
    std::vector<int> px;
    // (L1SAT: noc::PHYS_TENSIX_COLS; the loop before took column 8, which holds no Tensix, and stopped at 12)
    for (const int c : noc::PHYS_TENSIX_COLS) {
        if (int64_t(px.size()) < std::max<int64_t>(kw.gx, 1)) {
            px.push_back(c);
        }
    }
    const int64_t nbk = int64_t(bank.size()), gx = kw.gx, s = Nt / pcn, q = B / G;
    // per NoC: link (x, y) -> (x + 1, y) / (x, y + 1) (NoC0) or (x, y - 1) / (x - 1, y) (NoC1), the injection and the
    // ejection port of (x, y)
    std::vector<double> ld(size_t(2 * 4 * NX * NY), 0.0), lw(ld.size(), 0.0);
    std::vector<double>* cur = &ld;  // the reads' loads, then the writes' (lw)
    auto at = [&](int noc, int kind, int x, int y) -> double& {
        return (*cur)[size_t(((noc * 4 + kind) * NY + y) * NX + x)];
    };
    // L1SAT: packets per (stream class: weight / activation / output, NoC, source node, destination node); the routes
    // are walked once per distinct flow below
    constexpr int NXY = NX * NY;
    static thread_local std::vector<double> cnt;  // (all zero between calls: the touched entries are reset below)
    cnt.resize(size_t(3 * 2 * NXY * NXY), 0.0);
    // (PLAN2: the touched entries as a bitmap, scanned in index order below: all zero between calls too)
    static thread_local std::vector<uint64_t> touched;
    touched.resize((cnt.size() + 63) / 64, 0);
    size_t ntouched = 0;
    int cls = 0;
    auto xy = [&](int64_t core) { return std::pair<int, int>{px[size_t(core % gx)], int(core / gx) + 2}; };
    const int n1 = 1 - n0;
    const auto* shc = (on_shards && kw.l1_cores && !kw.l1_cores->empty()) ? kw.l1_cores : nullptr;
    auto at_core = [&](int64_t i) {  // program core i (INPLACE: shard core i)
        if (shc && size_t(i) < shc->size()) {
            const auto& c = (*shc)[size_t(i)];
            return std::pair<int, int>{px[size_t(c.first) % px.size()], int(c.second) + 2};
        }
        // L1SAT BL1_COL: program core i column-major (mm2d_program.cpp)
        if (diag && gy > 0) {
            return std::pair<int, int>{px[size_t(i / gy)], int(i % gy) + 2};
        }
        if (strd && gy > 0) {  // L1SAT BL1_STRIDE (mm2d_program.cpp)
            const int64_t st = std::max<int64_t>(1, gy / std::max<int64_t>(1, (s * G + gx - 1) / gx));
            return std::pair<int, int>{px[size_t(i % gx)], int((st * (i / gx) + i % gx) % gy) + 2};
        }
        return xy(i);
    };
    const double fw = double(noc::flits(w_tb)), fa = double(noc::flits(atb)), fo = double(noc::wr_flits(ocb));
    const bool same_wa = fw == fa;
    auto add = [&](int noc, std::pair<int, int> a, std::pair<int, int> b, double) {
        // (a weight and an activation page on one route with equal flits are one flow: class 0)
        const int ck = (cls == 1 && same_wa) ? 0 : cls;
        const size_t ci = size_t(((ck * 2 + noc) * NXY + a.second * NX + a.first) * NXY + b.second * NX + b.first);
        if (cnt[ci] == 0.0) {
            touched[ci >> 6] |= uint64_t(1) << (ci & 63);
            ++ntouched;
        }
        cnt[ci] += 1.0;
    };
    auto walk = [&](int noc, std::pair<int, int> a, std::pair<int, int> b, double fl) {
        auto [x, y] = a;
        at(noc, 2, x, y) += fl;
        if (noc == 0) {
            while (x != b.first) { at(0, 0, x, y) += fl; x = (x + 1) % NX; }
            while (y != b.second) { at(0, 1, x, y) += fl; y = (y + 1) % NY; }
        } else {
            while (y != b.second) { at(1, 1, x, y) += fl; y = (y + NY - 1) % NY; }
            while (x != b.first) { at(1, 0, x, y) += fl; x = (x + NX - 1) % NX; }
        }
        at(noc, 3, x, y) += fl;
    };
    for (int64_t i = 0; i < s * G; ++i) {
        const int64_t x = i % s, g = i / s;
        const auto me = at_core(i);
        for (int64_t b = g * q; b < (g + 1) * q; ++b) {
            if (w_l1i) {
                for (int64_t k = 0; k < Kt; ++k) {
                    for (int64_t n = x * pcn; n < (x + 1) * pcn; ++n) {
                        const int64_t p = trb ? (b * Nt + n) * Kt + k : (b * Kt + k) * Nt + n;
                        const int noc = split && (((k % ibw) * pcn + (n - x * pcn)) & 1) ? n0 : n1;
                        // PV: a weight sharded by whole batches serves batch b from its shard core (WeightLayout::
                        // l1_shard_cores[b / l1_bps]); interleaved: page p's bank
                        const bool shw = !kw.l1wil && kw.l1bps && kw.l1_cores && size_t(b / kw.l1bps) < kw.l1_cores->size();
                        cls = 0;
                        if (shw) {
                            const auto& c = (*kw.l1_cores)[size_t(b / kw.l1bps)];
                            add(noc, {px[size_t(c.first) % px.size()], int(c.second) + 2}, me, fw);
                        } else {
                            add(noc, xy(bank[size_t(p % nbk)]), me, fw);
                        }
                    }
                }
            }
            if (in_l1i) {
                cls = 1;
                for (int64_t r = 0; r < Mt * Kt; ++r) {
                    add(n0, xy(bank[size_t((b * Mt * Kt + r) % nbk)]), me, fa);
                }
            }
            if (out_l1i) {
                cls = 2;
                for (int64_t m = 0; m < Mt; ++m) {
                    for (int64_t n = x * pcn; n < (x + 1) * pcn; ++n) {
                        add(n1, me, xy(bank[size_t(((b * Mt + m) * Nt + n) % nbk)]), fo);
                    }
                }
            }
        }
    }
    L1Links r;
    const double fcls[3] = {fw, fa, fo};
    r.flows.reserve(ntouched);
    for (size_t wd = 0; wd < touched.size(); ++wd) {  // (the order of the flows: deterministic, as the dense scan)
        for (uint64_t bits = touched[wd]; bits != 0; bits &= bits - 1) {
            const size_t i = wd * 64 + size_t(__builtin_ctzll(bits));
            const int d = int(i % NXY), sn = int((i / NXY) % NXY), nc = int((i / NXY / NXY) % 2), k = int(i / NXY / NXY / 2);
            cur = k == 2 ? &lw : &ld;
            walk(nc, {sn % NX, sn / NX}, {d % NX, d / NX}, cnt[i] * fcls[k]);
            r.flows.push_back({nc, sn % NX, sn / NX, d % NX, d / NX, int(fcls[k]), cnt[i]});
            cnt[i] = 0.0;
        }
        touched[wd] = 0;
    }
    for (size_t i = 0; i < ld.size(); ++i) {
        r.rd = std::max(r.rd, ld[i]);
        r.wr = std::max(r.wr, lw[i]);
        r.all = std::max(r.all, ld[i] + lw[i]);
    }
    return r;
}

// NAT round 3: the batched mode (a weight [B, K, N]: per-head / per-expert). Every core is its own in0 and in1 sender
// (no multicast): core (x, g) computes output columns [x pcn, (x + 1) pcn) of batches [g q, (g + 1) q), q = B / G,
// reading its activation rows (automatmul's in0 sender, Mt x ibw pages per K block) and its weight tiles (one request
// per tile, ibw x pcn per block) itself, both one block ahead in three slots (NAT-15). Priced from the 2D model's own
// constants: per block the slowest of the in1 reader (its issue, its response stream at C_REQ1_ALONE per request, its
// link), the in0 pages (C_ISS0_BLK + C_PG_L1 each, or the link) and the compute (pair_cycles per tile pair, c_blk per
// block); per batch the last block's compute, the activation and the output write; the cores together against the
// DRAM channels (8 x CH_PG_GBPS: weights, DRAM activations and outputs); one first read latency per core
// (L_PAGE_DRAM / L_RD_IN1); period() for the launch.
// Note: priced at F_MAX with no clock solve (f below; CLK: at the pinned clock when one is set, clk::price_clock).
// DESIGN §2.24 (NAT round 3, NAT-14, NAT-15), §2.47.
// PLAN2 (DESIGN 2.118): an L1 weight's link loads (l1_link_flits) and wormhole bounds (l1_wormhole) priced ahead. A
// first walk (collect) lists the keys of link_cache below in the order the search meets them (every one: no price);
// the pool then prices each key's loads, and in a second pass its wormhole bound, in that order, while the search
// walks as before and takes each value where it computed it (a pure function of the key), or computes it itself when
// no worker holds it. The search reads a bound only where it did (its lazy test), so its prices are the same.
struct L1Args {
    int64_t pcn, G, ibw;
    bool w_routed, split;
    int n0;
    bool v_in, dg, st;
};
using L1Key = std::tuple<int64_t, int64_t, int64_t, bool, bool, bool, bool, bool>;
struct L1Ahead {
    bool collect = true;
    std::vector<L1Args> args;  // per key, in the walk's order
    std::map<L1Key, size_t> idx;
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    // a key's flows from its load worker, for its wormhole worker (side_ok[k] once set)
    std::vector<std::vector<L1Links::Flow>> side;
    std::unique_ptr<std::atomic<bool>[]> side_ok;
    std::unique_ptr<plan_pool::Ahead<L1Links>> lf;
    std::unique_ptr<plan_pool::Ahead<double>> wh;
    void note(const L1Key& k, const L1Args& a) {
        if (idx.emplace(k, args.size()).second) {
            args.push_back(a);
        }
    }
    // a worker's value of key k (waiting while one holds it); false: none had taken it (the caller computes it)
    bool take_links(const L1Key& k, L1Links& out) {
        const auto i = idx.find(k);
        if (!lf || i == idx.end() || !lf->wait_or_skip(i->second)) {
            return false;
        }
        out = lf->take(i->second);
        return true;
    }
    bool take_wh(const L1Key& k, double& out) {
        const auto i = idx.find(k);
        if (!wh || i == idx.end() || !wh->wait_or_skip(i->second)) {
            return false;
        }
        out = wh->take(i->second);
        return true;
    }
    ~L1Ahead() {
        cancel->store(true);  // (the workers' bounds still running stop; the Aheads then wait for them)
        wh.reset();
        lf.reset();
    }
};
static L1Links l1_links_of(const CandKw& kw, int64_t Mt, int64_t Kt, int64_t Nt, int64_t B, const Io& io, uint32_t w_tb,
                           int64_t gy, const L1Args& a) {
    return l1_link_flits(kw, Mt, Kt, Nt, B, a.pcn, a.G, a.ibw, a.w_routed, !io.din && !io.in_mh, !io.dout, a.split,
                         kw.trb, double(w_tb), double(kw.atb), double(kw.ocb), a.n0, a.v_in, gy, a.dg, a.st);
}

static std::optional<std::pair<double, Chunk>> plan_batched_walk(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, uint32_t B, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw,
    L1Ahead* la) {
    const double f = clk::price_clock(), fk = f * 1e3;  // CLK: F_MAX unless pinned
    const int64_t ncores = int64_t(grid.first) * grid.second;
    const double atb = double(kw.atb), ocb = double(kw.ocb);
    std::optional<std::pair<double, Chunk>> best;
    // debug hook AMM_BATCHED=pcn:G:ibw (0 = any): only those configurations (measurement probes)
    // (an environment variable, not a _debug.py table entry; default unset: every configuration)
    int64_t f_pcn = 0, f_G = 0, f_ibw = 0;
    if (const char* v = std::getenv("AMM_BATCHED"); v && *v) {
        std::sscanf(v, "%lld:%lld:%lld", reinterpret_cast<long long*>(&f_pcn), reinterpret_cast<long long*>(&f_G),
                    reinterpret_cast<long long*>(&f_ibw));
    }
    // NWT-3 debug hook AMM_BL1=mask (an environment variable, measurement probes only): the L1 variant flags
    // (automatmul_program_config.hpp BL1_*) instead of the priced choice
    int64_t f_bl1 = -1;
    if (const char* v = std::getenv("AMM_BL1"); v && *v) {
        f_bl1 = std::atoll(v);
    }
    const uint32_t bl1 = f_bl1 >= 0 ? uint32_t(f_bl1) : 0u;
    const bool inplace = (bl1 & BL1_INPLACE) && kw.l1bps > 0;
    std::map<std::tuple<int64_t, int64_t, int64_t, bool, bool, bool, bool, bool>, L1Links> link_cache;  // NWT-3: l1_link_flits
    // PV: an L1 weight's tie preference (DESIGN §2.0 "Ties": a measured preference): within TIE, more cores. At a
    // die-wide bound (the links, their wormhole occupancy) the candidates price the same; measured, the one on more cores is faster every
    // time: GDN B384 SPLIT on 96 cores 28.4 us (286156, 289046) vs 64 cores 30.8 (288959); P V and Q K^T at 32 heads,
    // S 128, d 128, K / V interleaved: 64 cores 3.69 / 3.65 us (288959) vs 32 cores 5.39 / 5.37 (289046)
    int64_t best_cores = 0;
    // (then, at equal cores, the variant's measured rank: SPLIT with the in0 RISC on NoC0 first, then TT2 with the weight
    // on NoC0, then the rest; every measured tie: GDN B384 23 27.66 us vs 7 28.44 (289292); P V 8 heads S 1024 / 4096
    // d 128 V interleaved 23 5.85 / 16.28 vs 3 9.51 / 19 27.55 (289046 / 289292); 32 heads S 1024 d 128 pcn 2: 23 11.67,
    // 3 11.77, 7 14.98, 19 14.93 (289046))
    // (L1SAT: on column-major cores SPLIT with the in0 RISC on NoC0 measured last of the four, 1.4-1.5x the best: QB2
    // 291402, P V 32 heads d 64 pcn 1 ibw 4: 12.59 vs 8.16 us, d 128 pcn 2 ibw 4: 16.74 vs 11.68; NoC0 brings its
    // responses down the reader's column, which column-major fills; rank 3 there)
    // (PV2: the read-ahead pipe after TT2 on column-major cores: at the launch floor they price the same, and TT2 measured
    // faster: Galaxy 298382, Q K^T 8 heads S 256 d 64 K interleaved, TT2 ibw 2 2.669 us vs the pipe ibw 1 2.698)
    auto vrank = [](uint32_t v) {
        if (v & BL1_COL) {
            return (v & BL1_SPLIT) && (v & BL1_N0) ? 3 : !(v & (BL1_TT2 | BL1_SPLIT)) ? 2 : 1;
        }
        return (v & BL1_SPLIT) && (v & BL1_N0) ? 0 : (!(v & BL1_N0) && !(v & BL1_SPLIT)) ? 1 : 2;
    };
    int best_rank = 4;
    for (int64_t pcn = 1; pcn <= int64_t(Nt); ++pcn) {
        // (PV: the in-place batch-sharded weight needs pcn = N, also above 16: Q K^T with K^T sharded, N = S)
        const bool pcn_inplace = kw.l1b && kw.l1bps && pcn == int64_t(Nt);
        if (Nt % pcn || (pcn > 16 && !pcn_inplace) || (f_pcn && pcn != f_pcn) || (inplace && pcn != int64_t(Nt))) {  // (pcn, ibw <= 16: search limits, PROVENANCE UNKNOWN)
            continue;
        }
        const int64_t s = Nt / pcn;
        for (int64_t G = 1; G <= int64_t(B); ++G) {
            if (B % G || s * G > ncores || (f_G && G != f_G) || (inplace && int64_t(B) / G != int64_t(kw.l1bps))) {
                continue;
            }
            const int64_t q = B / G, cores = s * G;
            for (int64_t ibw = 1; ibw <= int64_t(Kt); ++ibw) {
                if (Kt % ibw || ibw > 16 || (f_ibw && ibw != f_ibw)) {
                    continue;
                }
                const int64_t nb = Kt / ibw;
                const int64_t s0 = nb * q > 1 ? 3 : 1;  // mm2d_program batched_slots: both readers one block ahead
                for (int64_t sh = 1; sh <= int64_t(Mt); ++sh) {
                    if (Mt % sh) {
                        continue;
                    }
                    int64_t sw = 0;
                    for (int64_t d = 1; d <= pcn; ++d) {
                        if (pcn % d == 0 && sh * d <= 4) {
                            sw = d;
                        }
                    }
                    if (!sw || (kw.pair && sw % 2)) {
                        continue;
                    }
                    // NWT-3 (DESIGN 2.43): the batched mode with its weight in L1, per core in cycles at f. Per block
                    // the slowest of the in1 read, the in0 read and the compute; per batch its blocks, then the last
                    // block's compute, the activation and the output write, all on the core's own RISCs; together
                    // with the die's busiest NoC link (l1_link_flits: every L1-to-L1 page on its route).
                    //  in1, read ahead (the 3-slot pipe, NAT-15): its issue or its responses' stream into the core's
                    //    port (one flit per cycle, Spec: NOC-1), the latency hidden after the first block;
                    //  TT2 (two slots, tt-metal's read): issue, the first response (L_PAGE_L1, Measured), the rest
                    //    streaming: nothing in flight between blocks;
                    //  SPLIT: the in1 RISC's even tiles on NoC0 and the in0 RISC's odd tiles after its activation
                    //    pages on NoC1, both landed (each a TT2 read of its share);
                    //  INPLACE: no in1 read (the shard is the CB).
                    //  out: Mt pcn tiles injected (wr_flits each); acked per subblock (L_PAGE_L1 round trip each)
                    //    unless WFLUSH.
                    auto price_l1 = [&](bool v_in, bool v_split, bool v_tt2, bool v_wf, bool v_n0, bool v_dg, bool v_st) -> double {
                        const double lat = noc::at_clock_us(C::L_PAGE_L1, 0.0, fk / 1e3) * fk;
                        const double fw = double(noc::flits(double(w_tb)));
                        const double fa = double(noc::flits(atb));
                        const double fo = noc::wr_flits(ocb);
                        const double nreq = double(ibw * pcn), nin0 = double(Mt * ibw);
                        // PV: an L1 activation block: its issue, or its responses' flits into the core's ejection port
                        // (one flit per cycle); the links the readers share: l1_link_flits (ph below). (FAB: a DRAM
                        // activation's further pieces under the fabric bit, as below; PV: only when the in0 RISC reads
                        // on NoC1: with BL1_N0 its DRAM reads are on NoC0, whole, amm_rd1.h)
                        const double in0_x = (io.din && !v_n0 && rd1_split() && rd1_ws() >= 0.0)
                                                 ? nin0 * (double(rd1_pieces(atb)) - 1.0) * rd1_ws() : 0.0;
                        const double in0_l1 = !io.din ? std::max(C::C_ISS0_BLK + nin0 * C::C_PG_L1, nin0 * fa)
                                                      : std::max(C::C_ISS0_BLK + nin0 * C::C_PG_L1 + in0_x,
                                                                 nin0 * atb / C::LINK_B_CLK);
                        double in1 = 0.0, in0 = in0_l1, lat_first = lat;
                        if (v_split) {
                            const double ne = std::ceil(nreq / 2.0), no = nreq - ne;
                            in1 = std::max(C::C_ISS1_BLK + lat + ne * fw,
                                           C::C_ISS0_BLK + lat + nin0 * fa + no * fw);
                            in0 = 0.0;
                            lat_first = 0.0;
                        } else if (v_tt2) {
                            in1 = C::C_ISS1_BLK + lat + nreq * fw;
                            lat_first = 0.0;
                        } else if (!v_in) {
                            // PV2 (DESIGN 2.101): the read-ahead pipe keeps two blocks in flight, so a block's issue,
                            // first response and stream (TT2's per-block read) are shared by two blocks (Little's law
                            // with two in flight): a block costs at least half of that, besides its issue and its
                            // responses at the ejection port
                            in1 = std::max({C::C_ISS1_BLK + nreq * C::C_PG_L1, nreq * fw,
                                            (C::C_ISS1_BLK + lat + nreq * fw) / 2.0});
                        }
                        const double cyc = internal::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, kw.dst16, kw.mmb);
                        const double comp = double(Mt * pcn * ibw) * cyc + internal::c_blk(sh * sw, nb, false);
                        const double blk = std::max({in1, in0, comp});
                        const double nsub = double((Mt / sh) * (pcn / sw));
                        // KRN (DESIGN.md 2.41): a DRAM output goes posted (no ack per subblock, as WFLUSH for an L1
                        // output) and the writer's fence closes it once
                        const bool pw = posted_out(io, io.dout);
                        const double out = double(Mt * pcn) * fo + ((v_wf || pw) ? 0.0 : nsub * lat);
                        // PV: more than one K block spills the fp32 partials, and the last block reloads them before
                        // its matmul (mm2d_compute; the measured reload, internal::reload_cycles: 379 cycles at 4 tiles;
                        // exabox 288959 P V 4:8:2 N0, the unpacker idles 725-870 cycles before the last block)
                        // PV4 (DESIGN 2.104, PV4-1 open): with one output subblock per core (sh = Mt, sw = pcn) the
                        // kernel keeps the sum in Dst (mm2d_compute AMM_DSTRES) and runs no reload; the price keeps
                        // it. Priced at 0 it moved 17 Galaxy cells, 12 of them to configurations 1.02-1.45x slower
                        // than the unmoved pick on the same kernel (3 faster, 2 equal; Galaxy 298831): it exposes the
                        // wormhole bound's over-price of few-reader L1 streams (PV2-1), which binds the unmoved pick
                        const double rl = nb >= 2 ? internal::reload_cycles(Mt * pcn, kw.dst16) : 0.0;
                        const double tail = comp + rl + double(Mt * pcn) * std::abs(act_cyc) + out;
                        // PV: the core's q nb blocks are one pipeline (both readers one block ahead, the next batch's
                        // first block included): the first block's read, then each further block at the slowest of its
                        // read and the previous block's compute, then the last block's compute and the output. (The
                        // form before charged nb blk + the last compute per batch: one compute twice when compute
                        // binds; P V 4:8:8 priced 3.27 us, measured 2.84.) Each batch's reload; with an in1 read (TT2 /
                        // SPLIT) the in1 RISC writes a batch before it reads the next (NWT-3 mechanism 1): that write
                        // is serial, per batch; INPLACE's in1 RISC only writes, under the next batch's blocks.
                        const double first = (v_tt2 || v_split) ? in1 : in0;
                        const double wser = (v_tt2 || v_split) ? out : 0.0;
                        const double core = lat_first + first + double(q * nb - 1) * blk + double(q) * rl +
                                            double(q - 1) * wser + tail + (pw ? fence_cycles(Mt, pcn) : 0.0);
                        const double dram_b = (io.din ? double(B) * Mt * Kt * atb * s : 0.0) +
                                              (io.dout ? double(B) * Mt * Nt * ocb : 0.0);
                        const double dram_c = dram_b / (8.0 * C::CH_PG_GBPS) * f + tail;
                        // PV: the weight's L1 banks serve its B Kt Nt pages (each read once), one read at a time per bank:
                        // the L1 target service then the response's flits on the bank's port (NWT R3's serve term, the
                        // lone-read decomposition, MEAS_dm s10.6), over the l1b banks (interleaved: every bank; sharded
                        // by batch: the shard cores, each read by the s column cores of its batches). INPLACE reads none.
                        const double serve = v_in ? 0.0
                                                  : lat + double(B) * Kt * Nt / double(std::max<uint32_t>(1, kw.l1b)) *
                                                              (double(noc::T_SVC_L1) + fw) + tail;
                        double tc = std::max({core, dram_c, serve});
                        if (!best || batched_period(tc, fk, uint32_t(cores), 4) < best->first * (1 - TIE)) {
                            // (SPLIT's odd tiles, (k mod ibw) pcn + n odd, depend on ibw only when pcn and ibw are both odd)
                            const auto key = std::make_tuple(pcn, G, (v_split && pcn % 2 && ibw % 2) ? ibw : 0, v_split, v_in,
                                                             v_n0, v_dg, v_st);
                            auto it = link_cache.find(key);
                            if (it == link_cache.end()) {
                                // (PV: a batch-sharded weight read by TT2 / SPLIT is routed from its shard cores)
                                const bool w_routed = !v_in && (kw.l1wil || (kw.l1bps && kw.l1_cores && !kw.l1_cores->empty()));
                                const L1Args a{pcn, G, ibw, w_routed, v_split, v_n0 ? 0 : 1, v_in, v_dg, v_st};
                                if (la != nullptr && la->collect) {  // (PLAN2: the first walk lists the keys only)
                                    la->note(key, a);
                                    return std::numeric_limits<double>::infinity();
                                }
                                L1Links lk;
                                if (la == nullptr || !la->take_links(key, lk)) {
                                    lk = l1_links_of(kw, Mt, Kt, Nt, B, io, w_tb, int64_t(grid.second), a);
                                }
                                it = link_cache.emplace(key, std::move(lk)).first;
                            }
                            // the cores run their batches in step (one program launch, the same block schedule):
                            // per batch a read phase (its share of the reads' busiest link, the compute of all but
                            // the last block under it: two slots), the last block's compute, then a write phase (its
                            // share of the writes' busiest link): the in1 RISC writes the batch before it reads the
                            // next one, so the two phases do not overlap
                            L1Links& lk = it->second;
                            const double ph = lat + double(q) * (std::max(lk.rd / double(q), double(nb - 1) * comp) +
                                                                 comp + rl + lk.wr / double(q));
                            tc = std::max(tc, ph);
                            // L1SAT: the streams' wormhole occupancy (l1_wormhole), the first read's latency ahead of
                            // it and the last block's compute after it (it replaces the fitted L1_SAT stream rate)
                            // (lazily: only while it can still win; the plain link load is its floor)
                            if (lk.wh < 0.0 && (!best || batched_period(std::max(tc, lat + lk.all + comp), fk,
                                                                        uint32_t(cores), 4) < best->first * (1 - TIE))) {
                                double v = 0.0;
                                lk.wh = (la != nullptr && la->take_wh(key, v)) ? v : l1_wormhole(lk.flows);
                            }
                            tc = std::max(tc, lat + std::max(lk.wh, lk.all) + comp);
                        }
                        return batched_period(tc, fk, uint32_t(cores), 4);  // in0, in1, out, partials
                    };
                    // NWT-3: an L1 weight is priced per variant (BL1_*): AMM_BL1 forces one; else every variant its
                    // layout admits (INPLACE only for a batch-sharded weight on its shard cores). A DRAM weight keeps
                    // its price and variant 0 (its paths are not touched).
                    uint32_t vs[16] = {bl1};
                    int nv = 1;
                    if (kw.l1b && f_bl1 < 0) {
                        if (kw.l1bps && pcn == int64_t(Nt) && q == int64_t(kw.l1bps)) {
                            vs[0] = BL1_INPLACE | BL1_WFLUSH;
                            nv = 1;
                        } else if (kw.l1bps && !kw.l1wil && int64_t(B) % int64_t(kw.l1bps) == 0 &&
                                   int64_t(B) / int64_t(kw.l1bps) <= ncores) {
                            // L1SAT: a batch-sharded weight is read in place (INPLACE) wherever that runs; reading it
                            // from its shard cores over the NoC measured 1.4-4.5x tt-metal (PV round 1, exabox 288959:
                            // pcn 1 on 32 cores 4.15 / 6.29 us vs 2.92) by a mechanism neither the links nor the
                            // wormhole bound price (L1SAT, DESIGN 2.43): not a candidate then
                            continue;
                        } else {
                            vs[0] = BL1_TT2 | BL1_WFLUSH;
                            vs[1] = BL1_SPLIT | BL1_TT2 | BL1_WFLUSH;
                            // PV2 (DESIGN 2.101): also the in1 read one block ahead (three slots, AMM_IN1_PIPE), on
                            // column-major cores only (below), when its two blocks in flight stay within L1SAT-1's
                            // per-core limit (16 weight tiles in flight, the TT2 block's limit: 2 pcn ibw <= 16; NWT-3's
                            // B384 loss, 59.2 vs 38.9 us, 286127, was 2 x 16 tiles on row-major cores). It has no
                            // per-block first-response gap (TT2's): Galaxy 298382 P V 32 heads d 64 V interleaved
                            // S 4096 pcn 1 ibw 2 27.04 us vs TT2 ibw 4 28.19 (tt-metal 27.82), S 1024 8.42 vs 9.31 (8.61)
                            vs[2] = BL1_WFLUSH;
                            nv = 3;
                        }
                        // PV: each also with the NoCs swapped (BL1_N0), priced by its own link loads
                        for (int i = 0; i < nv; ++i) {
                            vs[nv + i] = vs[i] | BL1_N0;
                        }
                        nv *= 2;
                        // L1SAT: each also column-major (BL1_COL, tt-metal's placement), priced by its routes. (BL1_STRIDE
                        // is not a candidate: its scattered cores are one dispatch core range each, and the launch then
                        // costs ~0.82 us per range, unpriced: Galaxy 290512, 16 / 32 ranges 13.4 / 26.4 us sustained
                        // whatever the data; DESIGN 2.43 L1SAT)
                        // (not SPLIT with the in0 RISC on NoC0: on column-major cores NoC0 brings both RISCs' responses
                        // down the readers' column, which column-major fills; measured 1.4-1.5x the other column-major
                        // variants, QB2 291402, and the bound does not separate it: L1SAT-1)
                        if (!(vs[0] & BL1_INPLACE)) {
                            const int n0v = nv;
                            for (int i = 0; i < n0v; ++i) {
                                if (!((vs[i] & BL1_SPLIT) && (vs[i] & BL1_N0))) {
                                    // PV2 (DESIGN 2.101): TT2 with the in0 RISC on NoC0 on column-major cores takes the
                                    // activation in two slots (BL1_I0S2, tt-metal's reuse reader). With three the in0 RISC
                                    // kept up to two blocks in flight on the NoC that brings responses down the readers'
                                    // columns, which column-major fills: 1.13-1.15x the same variant with the NoCs the
                                    // other way round, which the bound prices the same (an occupancy, blind to bytes in
                                    // flight: L1SAT-1). Galaxy 298186, P V 32 heads d 64 V interleaved pcn 1 ibw 4:
                                    // S 1024 9.36 -> 8.38 us (the other way round 8.32), S 4096 31.98 -> 27.90 (27.88)
                                    const uint32_t i0 = ((vs[i] & BL1_TT2) && (vs[i] & BL1_N0)) ? BL1_I0S2 : 0u;
                                    vs[nv++] = vs[i] | BL1_COL | i0;
                                }
                            }
                            // PV2: the pipe on column-major cores only (where it was measured); not row-major
                            // PV6 (DESIGN 2.107): on row-major cores SPLIT's NoC-swap twins (the same reads on the
                            // other NoCs, BL1_N0) are decided by the measured order, not by the bound: the in0 RISC's
                            // half (the activation and the odd tiles, the heavier) binds SPLIT's block and runs faster
                            // on NoC0, so 23 over 7. Every measured pair goes that way (GDN B384 Galaxy, stamped: 23 /
                            // 7 0.914 fp32, 0.957 bf16, 299379; P V, QB2 L1SAT probes 0.50 / 0.77), while the bound
                            // priced GDN's 7 2.0 % under 23: it puts the same flows on swapped NoCs and separates them
                            // only to within its own accuracy. Zones (299379, fp32, per core): the in1 RISC waits for
                            // the in0 RISC's half 6554 cycles with it on NoC1, 3910 on NoC0; its barrier 12686 vs
                            // 10152; the even half the same on either NoC. (TT2's twins 3 / 19 stay priced: QB2 Q K^T 8
                            // heads S 256 d 64 without 19 measured 1.019 on a Galaxy die, 299474.)
                            int k = 0;
                            for (int i = 0; i < nv; ++i) {
                                const uint32_t w = vs[i];
                                const bool twin_out = !(w & BL1_COL) && (w & BL1_SPLIT) && !(w & BL1_N0);
                                if (!twin_out && ((w & (BL1_TT2 | BL1_SPLIT)) || (w & BL1_COL))) {
                                    vs[k++] = w;
                                }
                            }
                            nv = k;
                        }
                    }
                    for (int vi = 0; vi < nv; ++vi) {
                    const uint32_t v = vs[vi];
                    const bool v_in = kw.l1b && (v & BL1_INPLACE) && kw.l1bps > 0;
                    const bool v_split = kw.l1b && (v & BL1_SPLIT) && !v_in;
                    const bool v_tt2 = kw.l1b && (v & (BL1_TT2 | BL1_SPLIT)) && !v_in;
                    const bool v_wf = (v & BL1_WFLUSH) && !io.dout;
                    const bool v_n0 = kw.l1b && (v & BL1_N0);
                    const bool v_dg = kw.l1b && (v & BL1_COL) && !v_in;  // L1SAT: column-major placement
                    const bool v_st = kw.l1b && (v & BL1_STRIDE) && !v_in && !v_dg;  // L1SAT: strided placement
                    // L1SAT-1 (DESIGN 2.43 L1SAT, open): a TT2 / SPLIT block's reads are issued together and the
                    // wormhole bound does not see the burst; above 16 weight tiles per block a core's read measured
                    // 1.1-2.0x slower than the same streams in smaller blocks (QB2 291402: Q K^T 32 heads S 4096 d 128
                    // pcn 16 ibw 4 80.4 us vs pcn 8 ibw 1 40.1; P V d 128 pcn 2 ibw 8 1.6x ibw 2, 289046). Search
                    // limit, as pcn / ibw <= 16 above (a candidate bound, not a price)
                    if (v_tt2 && pcn * ibw > 16) {
                        continue;
                    }
                    // PV2: the L1 weight's read-ahead pipe holds two blocks in flight: the same per-core limit
                    if (kw.l1b && !v_tt2 && !v_in && 2 * pcn * ibw > 16) {
                        continue;
                    }
                    // PV3 (DESIGN 2.102): one batch per core in at most two K blocks gives the pipe nothing to read
                    // ahead of. One block reads as TT2 at the same ibw. With two, block 1's reads go out right after
                    // block 0's (its slot is free), so the pipe reads what TT2 reads at twice the ibw in one block,
                    // and adds a K split: the last block's partials reload after the last block lands (296-332
                    // unpacker cycles at one tile, 413 at two; Galaxy 298508 zones). TT2 at 2 ibw is a candidate
                    // under the same in-flight limit (2 pcn ibw <= 16), so the pipe is dominated there: measured
                    // 1.005-1.054x (298742). Not with the in0 RISC on NoC0 (BL1_N0): there TT2 takes the activation in
                    // two slots (BL1_I0S2) and the pipe in three, other reads (P V 32 heads S 256 d 64: the pipe
                    // 1:32:4 0.968x TT2 1:32:8)
                    if (kw.l1b && !v_tt2 && !v_in && !v_n0 && q == 1 && nb <= 2) {
                        continue;
                    }
                    const int64_t s1 = v_in ? 0 : (v_tt2 ? std::min<int64_t>(s0, 2) : s0);
                    const double cb = double(Mt * ibw * s0) * atb + double(pcn * ibw * s1 * w_tb) +
                                      double(Mt * pcn) * (ocb + 4096.0);
                    if (cb > double(budget)) {
                        continue;
                    }
                    double t = 0.0;
                    if (kw.l1b) {
                        t = price_l1(v_in, v_split, v_tt2, v_wf, v_n0, v_dg, v_st);
                    } else {
                        // NAT-15: both readers run one block ahead (AMM_IN1_PIPE, the in0 sender's prefetch), so a block
                        // costs each reader its own work, not a read latency: in1 the block's issue and its requests
                        // (C_ISS1_BLK + C_REQ1_ALONE per request: the 2D model's in1 block, measured) or its link; in0 its
                        // issue and pages (or link)
                        const double nreq1 = double(ibw * pcn);
                        // NWT R3: a weight in L1 (a runtime operand: interleaved, or sharded by batch): a request is an L1
                        // page read, issued as the in0 sender's L1 pages (C_PG_L1); in DRAM the 2D model's in1 request
                        const double in1_us = std::max(C::C_ISS1_BLK + nreq1 * (kw.l1b ? C::C_PG_L1 : C::C_REQ1_ALONE),
                                                       nreq1 * double(w_tb) / C::LINK_B_CLK) / fk;
                        // FAB (DESIGN.md 2.41 item 4): under the fabric bit the in0 sender (NoC1) reads each DRAM page in
                        // rd1_pieces(atb) commands: each further piece its plain issue (RD1_WS_PLAIN)
                        const double in0_x = (io.din && rd1_split() && rd1_ws() >= 0.0)
                                                 ? double(Mt * ibw) * (double(rd1_pieces(atb)) - 1.0) * rd1_ws() : 0.0;
                        const double in0_us = (io.din ? std::max(C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1 + in0_x,
                                                                 double(Mt * ibw) * atb / C::LINK_B_CLK)
                                                      : C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1) / fk;
                        const double cyc =
                            internal::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, kw.dst16, kw.mmb);  // CMO
                        const double comp_us = (double(Mt * pcn * ibw) * cyc + internal::c_blk(sh * sw, nb, false)) / fk;
                        const double blk = std::max({in1_us, in0_us, comp_us});
                        const double act_us = double(Mt * pcn) * std::abs(act_cyc) / fk;
                        const double out_us = double(Mt * pcn) * ocb / (C::LINK_B_CLK * fk);
                        // per batch: its blocks, then the last block's compute, the activation and the output write (the
                        // in1 RISC writes it; the next batch's first block is already in flight); once per core the first
                        // block's read latency (in0 page or in1 block, whichever lands later)
                        const double tail = comp_us + act_us + out_us;
                        const double lat0 = std::max(io.din ? noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, fk / 1e3) : noc::at_clock_us(C::L_PAGE_L1, 0.0, fk / 1e3), kw.l1b ? noc::at_clock_us(C::L_PAGE_L1, 0.0, fk / 1e3) : noc::at_clock_us(C::L_RD_IN1, noc::G_DOOR_NS, fk / 1e3));
                        // KRN (DESIGN.md 2.41): a posted DRAM output closes with the writer's fence (no ack per subblock)
                        const double fen = posted_out(io, io.dout) ? fence_cycles(Mt, pcn) / fk : 0.0;
                        const double core = lat0 + double(q) * (double(nb) * blk + tail) + fen;
                        const double dram_b = (io.din ? double(B) * Mt * Kt * atb * s : 0.0) +
                                              (io.dout ? double(B) * Mt * Nt * ocb : 0.0);
                        // the weight: interleaved over the 8 channels; height-sharded by batch (NAT-14) a batch lives in
                        // one bank and a group reads its batches one after the other, so min(8, G, banks holding data)
                        // channels serve it at once
                        const double w_b = kw.l1b ? 0.0 : double(B) * Kt * Nt * w_tb;  // (NWT R3: an L1 weight: below)
                        const double nbw = kw.bpb ? double(std::min<int64_t>({8, G, (int64_t(B) + kw.bpb - 1) / kw.bpb})) : 8.0;
                        const double dram_us = w_b / (nbw * C::CH_PG_GBPS * 1e3) + dram_b / (8.0 * C::CH_PG_GBPS * 1e3);
                        // NWT R3: an L1 weight's banks serve its B Kt Nt pages (each read once), one read at a time per
                        // bank: the L1 target service then the response's flits on its port (as serve_pg below); the
                        // pages spread over the l1b banks (interleaved: page rotation; sharded by batch: the shard cores)
                        const double serve_w_us = kw.l1b ? double(B) * Kt * Nt / double(kw.l1b) *
                                                               (double(noc::T_SVC_L1) + double(noc::flits(double(w_tb)))) / fk
                                                         : 0.0;
                        // with the channels the limit: every core keeps a block in flight, so they stream until the last
                        // block, then the first latency and the last batch's tail
                        // NAT-14: an activation L1-sharded over a few cores (tt-metal's batched DRAM-sharded I/O: whole
                        // batches per shard on the 8 bank workers): each shard core serves its in_mh x Kt pages to all s
                        // column cores of its batches, one read at a time: the L1 target service (noc::T_SVC_L1) then the
                        // response's flits on its port (_noc's lone-read decomposition, MEAS_dm s10.6)
                        const double serve_pg = double(noc::T_SVC_L1) + double(noc::flits(atb));
                        const double serve_us = (!io.din && io.in_mh) ? double(io.in_mh) * Kt * double(s) * serve_pg / fk
                                                                      : 0.0;
                        t = period(std::max({core, dram_us + lat0 + tail, serve_us + lat0 + tail,
                                                          serve_w_us + lat0 + tail}),
                                                uint32_t(cores), fk / 1e3);
                    }
                    // (ties: more cores, then the variant's measured rank, vrank above)
                    const bool l1_tie = kw.l1b && best && t <= best->first * (1 + TIE) &&
                                        (cores > best_cores || (cores == best_cores && vrank(v) < best_rank));
                    if (!best || t < best->first * (1 - TIE) || l1_tie) {
                        best_cores = cores;
                        best_rank = vrank(v);
                        Chunk ch;
                        ch.cfg.grid_x = uint32_t(s);
                        ch.cfg.grid_y = uint32_t(G);
                        ch.cfg.cores = uint32_t(cores);
                        ch.cfg.pcm = Mt;
                        ch.cfg.pcn = uint32_t(pcn);
                        ch.cfg.ibw = uint32_t(ibw);
                        ch.cfg.sh = uint32_t(sh);
                        ch.cfg.sw = uint32_t(sw);
                        ch.cfg.l1acc = nb > 2;
                        ch.cfg.Mt = Mt;
                        ch.cfg.Nt = Nt;
                        ch.cfg.budget = budget;
                        ch.cfg.bq = uint32_t(q);
                        ch.cfg.bg = uint32_t(G);
                        ch.cfg.bl1 = kw.l1b ? v : 0u;  // NWT-3 (a DRAM weight: none)
                        ch.Mt = Mt;
                        ch.Nt = Nt;
                        ch.t_us = t;
                        best = std::make_pair(t, ch);
                    }
                    }  // variants
                }
            }
        }
    }
    return best;
}

std::optional<std::pair<double, Chunk>> plan_batched(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, uint32_t B, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw) {
    const unsigned nth = plan_pool::plan_threads();
    if (!kw.l1b || nth <= 1 || !kw.l1_bank_core || kw.l1_bank_core->empty() || !kw.gx) {
        return plan_batched_walk(Mt, Kt, Nt, B, dtype, fid, io, grid, budget, w_tb, act_cyc, kw, nullptr);
    }
    L1Ahead la;
    (void)plan_batched_walk(Mt, Kt, Nt, B, dtype, fid, io, grid, budget, w_tb, act_cyc, kw, &la);
    la.collect = false;
    const size_t n = la.args.size();
    if (n > 0) {
        const int64_t gy = int64_t(grid.second);
        L1Ahead* lp = &la;
        la.side.resize(n);
        la.side_ok = std::make_unique<std::atomic<bool>[]>(n);
        for (size_t k = 0; k < n; ++k) {
            la.side_ok[k].store(false);
        }
        auto never = [](size_t) { return -std::numeric_limits<double>::infinity(); };
        la.lf = std::make_unique<plan_pool::Ahead<L1Links>>(
            n,
            [&kw, &io, lp, Mt, Kt, Nt, B, w_tb, gy](size_t k) {
                L1Links r = l1_links_of(kw, Mt, Kt, Nt, B, io, w_tb, gy, lp->args[k]);
                lp->side[k] = r.flows;
                lp->side_ok[k].store(true, std::memory_order_release);
                return r;
            },
            never, [](const L1Links&) { return std::numeric_limits<double>::infinity(); },
            std::numeric_limits<double>::infinity(), 1.0, nth);
        auto cancel = la.cancel;
        la.wh = std::make_unique<plan_pool::Ahead<double>>(
            n,
            [&kw, &io, lp, Mt, Kt, Nt, B, w_tb, gy, cancel](size_t k) {
                if (cancel->load(std::memory_order_relaxed)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                if (lp->side_ok[k].load(std::memory_order_acquire)) {
                    return l1_wormhole(lp->side[k], cancel.get());
                }
                return l1_wormhole(l1_links_of(kw, Mt, Kt, Nt, B, io, w_tb, gy, lp->args[k]).flows, cancel.get());
            },
            never, [](const double&) { return std::numeric_limits<double>::infinity(); },
            std::numeric_limits<double>::infinity(), 1.0, nth);
    }
    return plan_batched_walk(Mt, Kt, Nt, B, dtype, fid, io, grid, budget, w_tb, act_cyc, kw, &la);
}

// NWT R1: sparse_matmul (MoE) on the batched mode's program shape. T items (b-sparse: (in0 batch, expert) pairs;
// a-sparse / both: (batch, expert); indexed: the k selected slots), of which the mask (runtime data) leaves nnz active.
// Every core of group g (G groups x s column parts, s = Nt / pcn) reads the mask itself, ranks the items in order and
// takes the active items of rank r = g (mod G): ceil(nnz / G) items whatever the mask, so the price needs only nnz.
// nnz unknown (ttnn's nnz=None): priced at nnz = T, an upper bound (the mask is runtime data; coordinator 2026-12-16).
// zero_fill: an expanded output whose inactive slots are written as zeros (tt-metal fills them in a separate op,
// sparse_matmul_device_operation.cpp zero_fill_on_matmul_cores); the inactive items, ranked the same way, cost each
// group ceil((T - nnz) / G) output blocks of zero tiles (its writer's link and the DRAM channels, no compute).
// Startup before the first weight read, serial on each core: the mask's pages (T / E reads of E x 2 B, issued
// together: one page latency + their bytes on the link) and the scan (amm_sparse.h mask_items: SP_SCAN cycles per
// visited entry; without zero fill a zero word, two inactive entries, SP_ZW).
// Per item (SPM7, DESIGN 2.86): its K blocks at the slowest of in1 / in0 / compute, or its own path: the blocks at the
// reader's loop plus the item boundary (the last block's reload and the writer's hold on the pushes), then the
// activation. DRAM (SPM): only the active items' expert weights, each item its expert's Kt Nt
// pages once over the s column parts; the mask is runtime data, so the busiest bank is bounded per expert: an
// interleaved expert's Kt Nt pages rotate over the 8 banks (at most ceil(Kt Nt / 8) on one), an expert of a weight
// height-sharded by batch (NAT-14, bpb experts per bank) lives on one bank, so up to min(A, bpb) active experts on one
// bank; an L1 weight (NAT-4 / NWT-3) is no DRAM read: its banks serve the pages (as plan_batched). The activation rows
// (once per column part) and every output slot (zeros included) spread over the 8 channels.
// SPM10 (DESIGN 2.91): the head's sparse law (SPM4, DESIGN 2.43 R1 SPM4, device-validated on the release head: every
// pick <= tt-metal on Galaxy and QB2), kept verbatim as the plan family plan_sparse falls back to (see plan_sparse).
namespace spm4 {
namespace {
// SP_SCAN: cycles per visited mask entry (amm_sparse.h mask_items' visit: the halfword extract, compare, branch, the
// rank counter's add / compare / reset, and for a kept item two halfword stores and the count). SP_ZW: a zero word
// without zero fill (load, compare, branch, add, loop). Derived: the loops' instruction counts, one cycle each plus the
// L1 load-use stall; not measured yet (SPM device job). [NM]
constexpr double SP_SCAN = 8.0;
constexpr double SP_ZW = 5.0;

// SPM4 (hook SP_DOOR=1, off by default until the sparse sweeps validate it): agent GDDR's per-(source core, door) read
// law (scratchpad gddr HANDOFF, 2026-12-18), the parts plan_sparse does not already price: a reader with n reads in
// flight to one door gets at most n per round trip (Little's law; RT = a lone DRAM read's pieces in series, noc::lat_read's
// terms at the worst case over a core's doors, FENCE_RT_HOPS, plus the page's flits), and each door serves its pages at
// noc::door_read_cycles (the channel bytes behind the column FIFO with k doors of the column busy, the per-request floor,
// the response flits). The reader's own issue loop stays plan_sparse's in1 term.
double sp_rt_cyc(double page_bytes) {
    return noc::C_ISS_FLOOR + 2.0 * (noc::L_INJ + noc::L_EJ) + double(noc::L_HOP * noc::FENCE_RT_HOPS) + noc::T_SVC_L1 +
           noc::T_SVC_DRAM_X + double(noc::flits(page_bytes));
}
// SPM4 (SP_DOOR): the sparse in1 reader-writer's loop, Measured (SPM2 zones, exabox 290861 / 291165: SP_ISS 73 cycles a
// tile, 361 a block for the rest of the loop: reserve, transaction ids, push, the item bookkeeping) [M]
constexpr double SP_LOOP_TILE = 73.0, SP_LOOP_BLK = 361.0;
// SPM4 (SP_DOOR; agent GDDR's law, scratchpad gddr proto/sphol.cpp): the request head-of-line wait a sparse core pays per
// K block, cycles: noc::hol_waits (N9 / N10, as cost1d's strip_hol_cyc) over the program's flows, one per (core, bank it
// reads): the core at its placement (row-major i = g s + x, or the multicast's row segments; the column model
// hw::model_columns, row y + 2), the bank's NoC0 door, request VC 1 (or bank & 3 under AutomatmulSparse::vc), the core's
// requests outstanding at that door (s1 - 1 blocks x its tiles of the bank per K block, averaged over 8 consecutive
// blocks), each door's piece noc::door_read_cycles(B, f, 4). The largest wait of any core.
double sp_hol_cyc(int64_t gx, int64_t Kt, int64_t Nt, int64_t pcn, int64_t G, int64_t ibw, int64_t s1, bool mc,
                  bool vc, double w_tb, double f_ghz) {
    const int64_t s = Nt / pcn;
    const auto px = hw::model_columns(uint32_t(gx));
    const int64_t gpr = std::max<int64_t>(1, gx / s);
    std::vector<std::pair<noc::XY, noc::XY>> flows;
    std::vector<int> vcs;
    std::vector<double> out;
    std::vector<int64_t> core;
    std::map<noc::XY, double> piece;
    const double pc = noc::door_read_cycles(w_tb, f_ghz, 4);
    for (int64_t i = 0; i < s * G; ++i) {
        const int64_t x = i % s, g = i / s;
        const int64_t lx = mc ? (g % gpr) * s + (s - 1 - x) : i % gx, ly = mc ? g / gpr : i / gx;
        if (lx >= int64_t(px.size())) {
            continue;
        }
        const noc::XY c{px[size_t(lx)], int(ly) + 2};
        double per[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t kb = 0; kb < 8; ++kb) {
            for (int64_t h = 0; h < ibw; ++h) {
                for (int64_t w = 0; w < pcn; ++w) {
                    per[(((kb * ibw + h) % Kt) * Nt + x * pcn + w) % 8] += 1.0 / 8.0;
                }
            }
        }
        for (int b = 0; b < 8; ++b) {
            if (per[b] <= 0.0) {
                continue;
            }
            const noc::XY d = noc::EP_NOC0[size_t(b)];
            flows.push_back({c, d});
            vcs.push_back(vc ? (b & 3) : 1);
            out.push_back(per[b] * double(std::max<int64_t>(1, s1 - 1)));
            core.push_back(i);
            piece[d] = pc;
        }
    }
    double mx = 0.0;
    for (const auto& [k, t] : noc::hol_waits(0, flows, vcs, out, piece, noc::REQ_DOOR_ACC, false, true)) {
        mx = std::max(mx, t);
    }
    return mx;
}

// SPM4: a sparse core's reads per DRAM bank. A DRAM-interleaved expert's tile (e Kt + k) Nt + n sits in bank
// ((e Kt + k) Nt + n) mod 8; the expert e only rotates the bank labels, so per column part x (columns [x pcn, (x + 1)
// pcn)) the multiset of tiles per bank over an item and per K block is the expert's. Returned: the worst column part's
// busiest bank over a whole item (tiles) and within one K block (tiles). An expert of a weight height-sharded by expert
// (bpb > 0) sits in one bank: all of a core's tiles of an item.
struct SpDoorPat {
    double item = 0.0;  // the busiest bank's tiles of one item (worst column part)
    double blk = 0.0;   // the busiest bank's tiles of one K block (worst column part and block)
    double parts = 0.0; // the most column parts reading one bank (its readers per group)
};
SpDoorPat sp_door_pattern(int64_t Kt, int64_t Nt, int64_t pcn, int64_t ibw, bool one_bank) {
    SpDoorPat r;
    if (one_bank) {
        r.item = double(Kt * pcn);
        r.blk = double(ibw * pcn);
        r.parts = double(Nt / pcn);
        return r;
    }
    int64_t parts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t x = 0; x < Nt / pcn; ++x) {
        int64_t item[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t kb = 0; kb < Kt / ibw; ++kb) {
            int64_t blk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t h = 0; h < ibw; ++h) {
                for (int64_t w = 0; w < pcn; ++w) {
                    const int64_t b = ((kb * ibw + h) * Nt + x * pcn + w) % 8;
                    ++blk[b];
                    ++item[b];
                }
            }
            for (int b = 0; b < 8; ++b) {
                r.blk = std::max(r.blk, double(blk[b]));
            }
        }
        for (int b = 0; b < 8; ++b) {
            r.item = std::max(r.item, double(item[b]));
            parts[b] += item[b] > 0 ? 1 : 0;
        }
    }
    for (int b = 0; b < 8; ++b) {
        r.parts = std::max(r.parts, double(parts[b]));
    }
    return r;
}
}  // namespace

static std::optional<std::pair<double, Chunk>> plan_sparse_spm4(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const SparseShape& sp, const std::string& dtype, const std::string& fid,
    Io io, std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw) {
    const double f = clk::price_clock(), fk = f * 1e3;  // CLK: F_MAX unless pinned
    const int64_t ncores = int64_t(grid.first) * grid.second;
    const double atb = double(kw.atb), ocb = double(kw.ocb);
    const int64_t T = sp.items, A = std::max<int64_t>(1, std::min<int64_t>(sp.nnz ? sp.nnz : sp.items, T));
    if (T <= 0) {
        return std::nullopt;
    }
    // SPM2: th-row activation / output tiles (tt-metal's tiny tiles): the caller's atb / ocb are th-row pages, the fp32
    // partials th x 32 x 4 B, and the pair cycles hw::mm_pair_cycles' at th (matmul_block: no row loop below 32 rows)
    const uint32_t th = sp.th ? sp.th : 32;
    const double ptb = double(th) * 32.0 * 4.0;
    const Fidelity fid_e = fid == "HiFi4" ? Fidelity::HiFi4 : (fid == "HiFi2" ? Fidelity::HiFi2 : Fidelity::LoFi);
    // SPM2: an L1 weight sharded over cores (l1shr x l1shc tiles per shard of the [E K, N] tile matrix): an expert's
    // tiles on one shard core are at most min(Kt, shr) x min(Nt, shc), and one shard holds tiles of at most
    // ceil((shr - 1) / Kt) + 1 experts (shr / Kt when its rows are whole experts), so the busiest shard core serves at
    // most min(A, that) active experts' tiles (the mask is runtime data: the bound, as the DRAM banks' below)
    const bool l1sh = kw.l1b && kw.l1shr && kw.l1shc;
    const int64_t sh_rows = int64_t(kw.l1shr), sh_cols = int64_t(kw.l1shc);
    const int64_t sh_exp = !l1sh ? 0
                           : (sh_rows % int64_t(Kt) == 0 || int64_t(Kt) % sh_rows == 0)
                               ? std::max<int64_t>(1, sh_rows / int64_t(Kt))
                               : (sh_rows - 1) / int64_t(Kt) + 2;
    const int64_t sh_tiles = !l1sh ? 0 : std::min<int64_t>(Kt, sh_rows) * std::min<int64_t>(Nt, sh_cols);
    // startup: the mask pages (or the index row) and the in1 reader-writer's scan (the in0 sender's, without zero
    // fill, is no longer). Indexed: every item visited once by the index loop (SP_SCAN each).
    const double pages = sp.mask_pages ? double(sp.mask_pages) : 1.0;
    const double scan_cyc = sp.indexed      ? double(T) * SP_SCAN
                            : sp.zero_fill ? double(T) * SP_SCAN
                                           : double(A) * SP_SCAN + double(T - A) / 2.0 * SP_ZW;
    // (PIN-1: the latencies at the call's clock, noc::at_clock_us)
    const double L_L1 = noc::at_clock_us(C::L_PAGE_L1, 0.0, fk / 1e3);
    const double L_DRAM = noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, fk / 1e3);
    const double L_IN1 = noc::at_clock_us(C::L_RD_IN1, noc::G_DOOR_NS, fk / 1e3);
    const double mask_us = (sp.mask_l1 ? L_L1 : L_DRAM) + (pages * double(sp.page_bytes) / C::LINK_B_CLK + scan_cyc) / fk;
    const double sp_cb = double(sparse_scratch_bytes(uint32_t(pages), sp.page_bytes, uint32_t(T), false)) +
                         double(sparse_scratch_bytes(uint32_t(pages), sp.page_bytes, uint32_t(T), true));
    const int64_t KtNt = int64_t(Kt) * Nt;
    // SPM4: the per-(source, door) term (hook SP_DOOR=1; off by default until validated, DESIGN 2.43 R1 SPM4)
    const bool door_term = debug::get_or("SP_DOOR", "0") == "1" && !kw.l1b;
    const bool frd_on = debug::get_or("SP_FASTRD", "0") == "1";
    std::map<std::array<int64_t, 6>, double> hol_memo;
    std::optional<std::pair<double, Chunk>> best;
    // SPM: the resident activation (amm_sparse AMM_SP_RES): items that share an in0 batch (b-sparse: the experts of one
    // activation row block, sp.in0_rows rows) read it once; the in0 CB holds the whole row block (nb slots, one per K
    // block) and the next item of the same row replays the slots (no read). A core's items span at most
    // min(q, in0_rows) rows.
    const int res_max = sp.in0_rows ? 1 : 0;
    // SPM2: debug hook SP_FORCE = "pcn:G:ibw:res:mc:s1:vc" ("*" any): only the matching candidates (a device sweep's A /
    // B; the minimax-regret rule then picks among them); SPM4: vc 1 the weight reads on static VC bank & 3
    struct SpForce {
        int64_t v[5] = {-1, -1, -1, -1, -1};
        int64_t s1 = 0;
        int64_t vc = -1;
        bool ok(int64_t pcn, int64_t G, int64_t ibw, int res, int mc) const {
            const int64_t c[5] = {pcn, G, ibw, res, mc};
            for (int i = 0; i < 5; ++i) {
                if (v[i] >= 0 && v[i] != c[i]) {
                    return false;
                }
            }
            return true;
        }
    } spf;
    if (const auto f = debug::get("SP_FORCE"); f && !f->empty()) {
        size_t p = 0;
        for (int i = 0; i < 7 && p <= f->size(); ++i) {
            const size_t e = std::min(f->find(':', p), f->size());
            const std::string t = f->substr(p, e - p);
            if (!t.empty() && t != "*") {
                (i < 5 ? spf.v[i] : i == 5 ? spf.s1 : spf.vc) = std::stoll(t);
            }
            p = e + 1;
        }
        spf.s1 = std::clamp<int64_t>(spf.s1, 0, 15);  // (the kernel's transaction ids)
    }
    // nnz unknown (ttnn's nnz=None): the mask is runtime data, so the pick minimises the worst ratio to the best plan
    // over active counts from one per mask row (A_lo) to every item (T): each candidate is priced at A_lo, their
    // geometric mean and T, and the one whose largest price / best-price-at-that-count is smallest wins (a minimax-regret
    // decision rule, no constant); the price reported is the upper bound (every item active). nnz known: its price.
    const int64_t A_lo = std::min<int64_t>(T, std::max<int64_t>(1, int64_t(pages)));
    std::vector<int64_t> Avs{A};
    if (!sp.nnz && A_lo < A) {
        Avs = {A_lo, std::max<int64_t>(A_lo, std::min<int64_t>(A, int64_t(std::llround(std::sqrt(double(A_lo) * A))))), A};
    }
    struct Cand {
        Chunk ch;
        std::vector<double> p;
        double burst = 0.0;  // SPM4 (SP_DOOR's tie rule): a reader's reads in flight to its busiest door, (s1 - 1) x tiles
        std::vector<double> bound;  // SPM4: the DRAM bound per active count
        bool dram_bound = false;    // SPM4: the DRAM bound binds at every active count
        double tpb = 0.0;           // SPM4: the busiest bank's tiles a reader asks for per K block
    };
    std::vector<Cand> cands;
    for (int64_t pcn = 1; pcn <= int64_t(Nt); ++pcn) {
        if (Nt % pcn) {  // (SPM: any divisor: a prime Nt (gpt-oss 23) keeps pcn = Nt; the CB budget bounds it)
            continue;
        }
        const int64_t s = Nt / pcn;
        for (int64_t G = 1; G <= std::min<int64_t>(T, ncores / s); ++G) {
            const int64_t q = (A + G - 1) / G, cores = s * G;
            for (int64_t ibw = 1; ibw <= int64_t(Kt); ++ibw) {
                if (Kt % ibw || ibw > 16) {
                    continue;
                }
                const int64_t nb = Kt / ibw;
                // SPM2: the weight's read-ahead slots (sparse_in1_slots; SP_FORCE's s1 for a sweep), within the CBs
                const int64_t s1_want = (spf.s1 > 0 && nb * q > 1) ? spf.s1
                                                                  : sparse_in1_slots(uint32_t(nb * q), uint32_t(ibw * pcn));
                // SPM2: the activation multicast (mc): each group's first core reads, the s - 1 others receive along
                // its row segment (groups of s cores on rows of gx: G <= (gx / s) gy)
                const int mc_max = (s > 1 && s <= int64_t(grid.first) &&
                                    G <= (int64_t(grid.first) / s) * int64_t(grid.second)) ? 1 : 0;
                for (int mc = 0; mc <= mc_max; ++mc) {
                // (res first: tied prices keep the first candidate, and the resident activation is the measured
                // preference at a tie: Galaxy 290514's forced-plan sweep, DESIGN 2.43 R1 round 3)
                for (int res = res_max; res >= 0; --res) {
                if (!spf.ok(pcn, G, ibw, res, mc)) {
                    continue;
                }
                // SPM4 (coordinator 2026-12-18, glm_gu): with the activation resident and one row block per core
                // (min(q, in0_rows) = 1) the multicast saves only each group's one read of that block, while its row-segment
                // placement moves every core's weight requests onto other links (unpriced: glm_gu mc 1 +17-25 % at
                // every ibw, QB2 291827). A decision rule, not a price: that candidate is not generated (SP_FORCE can force it)
                if (mc && res && std::min<int64_t>(q, std::max<int64_t>(1, int64_t(sp.in0_rows))) <= 1 && spf.v[4] != 1) {
                    continue;
                }
                const int64_t s0 = res ? nb : (nb * q > 1 ? 3 : 1);  // (the in0 sender's slots)
                for (int64_t sh = 1; sh <= int64_t(Mt); ++sh) {
                    if (Mt % sh) {
                        continue;
                    }
                    int64_t sw = 0;
                    for (int64_t d = 1; d <= pcn; ++d) {
                        if (pcn % d == 0 && sh * d <= 4) {
                            sw = d;
                        }
                    }
                    if (!sw) {
                        continue;
                    }
                    // CBs as plan_batched (the resident activation: its whole row block), plus each reader's mask
                    // scratch (build_sparse_program, sparse_scratch_bytes) and one zero tile for the fill
                    // (SPM: the indexed bias, two items' bias rows and the bias pass's fp32 scratch)
                    const double cb_rest = double(Mt * ibw * s0) * atb + double(Mt * pcn) * (ocb + ptb) + sp_cb +
                                           (sp.zero_fill ? ocb : 0.0) +
                                           (kw.bias ? double(2 * pcn * kw.bias_tb) + double(sh * sw) * ptb : 0.0);  // (SPM4: th-row scratch)
                    const double slot_b = double(pcn * ibw * w_tb);
                    const int64_t s1_fit = slot_b > 0 ? int64_t((double(budget) - cb_rest) / slot_b) : s1_want;
                    const int64_t s1 = std::min<int64_t>(s1_want, s1_fit);
                    if (s1 < std::min<int64_t>(s1_want, 3)) {
                        continue;
                    }
                    const double nreq1 = double(ibw * pcn);
                    // an L1 weight's request is an L1 page read (C_PG_L1, as plan_batched's NWT R3)
                    // (SPM4, SP_DOOR on a DRAM weight: the sparse reader's own loop and the request head-of-line wait)
                    double hol = 0.0;
                    if (door_term) {
                        const auto key = std::array<int64_t, 6>{pcn, G, ibw, s1, int64_t(mc), int64_t(spf.vc > 0)};
                        auto it = hol_memo.find(key);
                        if (it == hol_memo.end()) {
                            it = hol_memo
                                     .emplace(key, sp_hol_cyc(int64_t(grid.first), int64_t(Kt), int64_t(Nt), pcn, G, ibw, s1,
                                                              mc != 0, spf.vc > 0, double(w_tb), fk / 1e3))
                                     .first;
                        }
                        hol = it->second;
                    }
                    const double in1_iss_us =
                        door_term ? (SP_LOOP_BLK + nreq1 * SP_LOOP_TILE + hol) / fk
                                  : (C::C_ISS1_BLK + nreq1 * (kw.l1b ? C::C_PG_L1 : C::C_REQ1_ALONE)) / fk;
                    const double in1_us = std::max(in1_iss_us * fk, nreq1 * double(w_tb) / C::LINK_B_CLK) / fk;
                    const double in0_rd_us = (io.din ? std::max(C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1,
                                                                double(Mt * ibw) * atb / C::LINK_B_CLK)
                                                     : C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1) / fk;
                    // SPM2: with the multicast the sender's block also costs its loop and the row multicast (data
                    // reservation + flag, then per linked 16 KB packet: MC_COL_A / MC_COL_PKT, measured), overlapped
                    // with the next block's read (three slots)
                    const double mc_us = mc ? (C::C_LOOP0 + C::MC_COL_A +
                                               C::MC_COL_PKT * std::ceil(double(Mt * ibw) * atb / 16384.0)) / fk
                                            : 0.0;
                    const double in0_us = std::max(in0_rd_us, mc_us);
                    const double cyc =
                        th == 32 ? internal::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, kw.dst16, kw.mmb)  // CMO
                                 : hw::mm_pair_cycles(th, uint32_t(sh), uint32_t(sw), fid_e, w_tb, uint32_t(ibw), false);
                    const double comp_us = (double(Mt * pcn * ibw) * cyc + internal::c_blk(sh * sw, nb, false)) / fk;
                    const double blk = std::max({in1_us, in0_us, comp_us});
                    const double blk_rep = std::max(in1_us, comp_us);  // a replayed activation block: no read
                    const double act_us = double(Mt * pcn) * std::abs(act_cyc) / fk;
                    const double out_us = double(Mt * pcn) * ocb / (C::LINK_B_CLK * fk);
                    // SPM: the indexed bias: each item's bias row read (pcn tiles: their issue, one barrier's latency)
                    // and the last block's bias pass per subblock (mm2d_compute AMM_BIAS, bias_sub_cycles)
                    const double bias_us = kw.bias ? (double(pcn) * C::C_REQ1_ALONE / fk + L_IN1 +
                                                      double((Mt / sh) * (pcn / sw)) * bias_sub_cycles(double(sh * sw)) / fk)
                                                   : 0.0;
                    const double tail = comp_us + act_us + out_us + bias_us;
                    // SPM4 (SP_DOOR, GDDR's law): a core's busiest door gets at most n reads per round trip, n = its
                    // reads in flight there (the read-ahead's blocks in flight, max(1, s1 - 1), x the block's
                    // busiest-bank tiles; transaction ids cap the blocks at 15): per item its busiest bank's tiles x
                    // RT / n; and each bank's door serves its pages at noc::door_read_cycles (4 doors of a column busy)
                    double door_item_us = 0.0, door_req_cyc = 0.0, door_burst = 0.0;
                    if (door_term) {
                        const auto pat = sp_door_pattern(int64_t(Kt), int64_t(Nt), pcn, ibw, kw.bpb > 0);
                        door_burst = double(std::max<int64_t>(1, s1 - 1)) * pat.blk;  // the per-(core, door) depth n
                        const double inflight = double(std::min<int64_t>(15, std::max<int64_t>(1, s1 - 1))) * pat.blk;
                        door_item_us = pat.item * sp_rt_cyc(double(w_tb)) / inflight / fk;
                        door_req_cyc = noc::door_read_cycles(double(w_tb), fk / 1e3, 4);
                    }
                    const double lat0 =
                        mask_us + std::max(io.din ? L_DRAM : L_L1, kw.l1b ? L_L1 : L_IN1);
                    // amm_sp_in1rw.cpp writes the zero tiles while it would wait (a read barrier, the next output
                    // subblock): the fill costs nothing until it outgrows those waits; then the writer's own work
                    // bounds the core: its outgoing link (every output and zero tile) plus its weight reads' issue
                    // KRN (DESIGN.md 2.41): a posted DRAM output closes with the writer's fence, once per core, one
                    // read per bank written
                    // the price at Av active items (the rest zero-filled when the output is expanded)
                    double bound_dram = 0.0;
                    bool dram_binds = false;
                    auto price = [&](int64_t Av) {
                        const int64_t Zv = sp.zero_fill ? T - Av : 0;
                        const int64_t qv = (Av + G - 1) / G, zqv = (Zv + G - 1) / G;
                        const int64_t rv = res ? std::min<int64_t>(qv, sp.in0_rows) : qv;
                        const double wtiles = double((qv + zqv) * Mt * pcn);
                        const double fen = posted_out(io, io.dout) && wtiles > 0
                                               ? noc::fence_cyc(int(std::min(8.0, wtiles))) / fk
                                               : 0.0;
                        const double core = std::max({lat0 + double(nb) * (double(rv) * blk + double(qv - rv) * blk_rep) +
                                                          double(qv) * tail,
                                                      lat0 + double(qv + zqv) * out_us + double(qv * nb) * in1_iss_us,
                                                      lat0 + double(qv) * door_item_us + tail}) +
                                            fen;
                        // the activation rows read: every item's on each of the s column parts, or (resident) each
                        // group's rows once (the groups that get an item, at most min(q, in0_rows) rows each)
                        const double in0_reads = res ? double(std::min<int64_t>(G, Av)) * double(rv) : double(Av);
                        const double dram_b = (io.din ? in0_reads * Mt * Kt * atb * (mc ? 1 : s) : 0.0) +
                                              (io.dout ? double(Av + Zv) * Mt * Nt * ocb : 0.0) +
                                              (kw.bias ? double(Av) * Nt * double(kw.bias_tb) : 0.0);
                        // the busiest bank's weight pages (see above), then the spread activation / output bytes
                        const double wbank = kw.l1b  ? 0.0
                                             : kw.bpb ? double(std::min<int64_t>(Av, kw.bpb)) * double(KtNt)
                                                      : double(Av) * double((KtNt + 7) / 8);
                        // (SPM2: the output's pages at its busiest bank's share, sp.out_share: 1 / 8 interleaved)
                        const double out_b = io.dout ? double(Av + Zv) * Mt * Nt * ocb : 0.0;
                        const double dram_us =
                            door_term ? (wbank * door_req_cyc / fk +
                                         ((dram_b - out_b) / 8.0 + out_b * sp.out_share) / (C::CH_PG_GBPS * 1e3))
                                      : (wbank * w_tb + (dram_b - out_b) / 8.0 + out_b * sp.out_share) / (C::CH_PG_GBPS * 1e3);
                        // an L1 weight's banks serve its pages one read at a time (plan_batched's serve_w_us); SPM2:
                        // sharded over cores, the busiest shard core's active experts' tiles
                        const double svc = (double(noc::T_SVC_L1) + double(noc::flits(double(w_tb)))) / fk;
                        const double serve_w_us =
                            !kw.l1b ? 0.0
                            : l1sh  ? std::max(double(Av) * double(KtNt) / double(kw.l1b),
                                               double(std::min<int64_t>(Av, sh_exp) * sh_tiles)) * svc
                                    : double(Av) * double(KtNt) / double(kw.l1b) * svc;
                        // (SPM4: the DRAM bound alone and whether it binds, for the plateau rule below)
                        bound_dram = dram_us;
                        dram_binds = !kw.l1b && dram_us + lat0 + tail >= core && dram_us >= serve_w_us;
                        return period(std::max({core, dram_us + lat0 + tail, serve_w_us + lat0 + tail}),
                                      uint32_t(cores), fk / 1e3);
                    };
                    std::vector<double> pv, pb;
                    bool all_dram = true;
                    for (const int64_t Av : Avs) {
                        pv.push_back(price(Av));
                        pb.push_back(bound_dram);
                        all_dram = all_dram && dram_binds;
                    }
                    const double t = pv.back();  // the price at A (every item when nnz is unknown)
                    {
                        Chunk ch;
                        ch.cfg.grid_x = uint32_t(s);
                        ch.cfg.grid_y = uint32_t(G);
                        ch.cfg.cores = uint32_t(cores);
                        ch.cfg.pcm = Mt;
                        ch.cfg.pcn = uint32_t(pcn);
                        ch.cfg.ibw = uint32_t(ibw);
                        ch.cfg.sh = uint32_t(sh);
                        ch.cfg.sw = uint32_t(sw);
                        ch.cfg.l1acc = nb > 2;
                        ch.cfg.Mt = Mt;
                        ch.cfg.Nt = Nt;
                        ch.cfg.budget = budget;
                        ch.cfg.bq = uint32_t(q);  // the most active items a group can get (the upper bound's)
                        ch.cfg.bg = uint32_t(G);
                        ch.cfg.sp_res = res != 0;
                        ch.cfg.sp_s1 = uint32_t(s1);
                        ch.cfg.sp_mc = mc != 0;
                        ch.cfg.sp_vc = (!kw.l1b && !kw.bpb && spf.vc > 0) ? uint32_t(std::min<int64_t>(spf.vc, 2)) : 0u;  // SPM4: forced only
                        ch.cfg.sp_frd = frd_on && !kw.l1b && !kw.bpb;    // SPM4: hook SP_FASTRD=1 (A / B until measured)
                        ch.Mt = Mt;
                        ch.Nt = Nt;
                        ch.t_us = t;
                        // SPM4: the reader's busiest-bank tiles per K block (a DRAM-interleaved weight; the plateau rule)
                        const double tpb = (!kw.l1b && !kw.bpb)
                                               ? sp_door_pattern(int64_t(Kt), int64_t(Nt), pcn, ibw, false).blk
                                               : 0.0;
                        cands.push_back(Cand{ch, std::move(pv), door_burst, std::move(pb), all_dram, tpb});
                    }
                }
                }  // res
                }  // mc
            }
        }
    }
    if (cands.empty()) {
        return best;
    }
    std::vector<double> lo(Avs.size(), 0.0);
    for (size_t i = 0; i < Avs.size(); ++i) {
        lo[i] = cands[0].p[i];
        for (const auto& c : cands) {
            lo[i] = std::min(lo[i], c.p[i]);
        }
    }
    double best_r = 0.0, best_burst = 0.0;
    for (const auto& c : cands) {  // (in generation order: ties keep the first, as the other planners)
        double r = 0.0;
        for (size_t i = 0; i < Avs.size(); ++i) {
            r = std::max(r, c.p[i] / lo[i]);
        }
        bool take = !best || r < best_r * (1 - TIE) || (r <= best_r * (1 + TIE) && c.p.back() < best->first * (1 - TIE));
        // SPM4 (SP_DOOR): within the tie band on both, a decision rule pending agent GDDR's loaded-door factor (the
        // 1D il tie rule's form, DESIGN 2.33): the smaller per-(core, door) depth (the request head-of-line it feeds;
        // deep same-door queues measured slower in every sparse sweep), then more readers
        if (!take && door_term && best && r <= best_r * (1 + TIE) && c.p.back() <= best->first * (1 + TIE)) {
            take = c.burst < best_burst || (c.burst == best_burst && c.ch.cfg.cores > best->second.cfg.cores);
        }
        if (take) {
            best_r = r;
            best_burst = c.burst;
            best = std::make_pair(c.p.back(), c.ch);
        }
    }
    // SPM4 (DESIGN 2.43 R1 SPM4, a decision rule like the 1D il tie rule, DESIGN 2.33): when the pick is DRAM-bound at
    // every active count, every candidate DRAM-bound at the same bound (within TIE at each count) ties on the bound: the
    // prices then differ only by the last block's tail (< 0.3 %), while the measured times differ by up to 18 % through
    // the door-side cost of a reader's per-block burst to one bank, which is not priced yet (agent GDDR's per-(source,
    // door) law). Among them: the smallest busiest-bank tiles per K block (the measured order in every sparse sweep:
    // Galaxy 291826 / QB2 291827), then more readers, then generation order. Not under SP_FORCE / SP_DOOR.
    if (best && !door_term && !debug::get("SP_FORCE")) {
        const Cand* b = nullptr;
        for (const auto& c : cands) {
            if (c.p.back() == best->first && c.ch.cfg.pcn == best->second.cfg.pcn && c.ch.cfg.bg == best->second.cfg.bg &&
                c.ch.cfg.ibw == best->second.cfg.ibw && c.ch.cfg.sp_res == best->second.cfg.sp_res &&
                c.ch.cfg.sp_mc == best->second.cfg.sp_mc && c.ch.cfg.sh == best->second.cfg.sh) {
                b = &c;
                break;
            }
        }
        // (scoped to the resident activation, where the evidence is: every sweep row behind the rule is res 1; a res 0
        // move, g4q_idx_dn 2:2:2 -> 4:5:1, measured +0.9 % Galaxy 292386 / +2.3 % QB2 292387)
        if (b && b->dram_bound && b->tpb > 0.0 && b->ch.cfg.sp_res) {
            const Cand* w = b;
            for (const auto& c : cands) {
                // (the same tiles per K block as the pick: the reader's priced loop per block is then the same, so the
                // candidates differ in how that block spreads over the banks and in the readers, not in loop work the
                // price may misjudge)
                if (!c.dram_bound || c.tpb <= 0.0 || !c.ch.cfg.sp_res ||
                    c.ch.cfg.pcn * c.ch.cfg.ibw != b->ch.cfg.pcn * b->ch.cfg.ibw) {
                    continue;
                }
                bool tie = true;
                for (size_t i = 0; i < Avs.size() && tie; ++i) {
                    tie = std::abs(c.bound[i] - b->bound[i]) <= TIE * b->bound[i];
                }
                if (tie && (c.tpb < w->tpb || (c.tpb == w->tpb && c.ch.cfg.cores > w->ch.cfg.cores))) {
                    w = &c;
                }
            }
            if (w != b) {
                best = std::make_pair(w->p.back(), w->ch);
            }
        }
    }
    return best;
}
}  // namespace spm4

namespace {
// SP_SCAN: cycles per visited mask entry (amm_sparse.h mask_items' visit: the halfword extract, compare, branch, the
// rank counter's add / compare / reset, and for a kept item two halfword stores and the count). SP_ZW: a zero word
// without zero fill (load, compare, branch, add, loop). Derived: the loops' instruction counts, one cycle each plus the
// L1 load-use stall; not measured yet (SPM device job). [NM]
constexpr double SP_SCAN = 8.0;
constexpr double SP_ZW = 5.0;

// SPM5 (DESIGN 2.86): the sparse weight reader's landing. A reader (amm_sp_in1rw.cpp) issues a K block's tiles at once
// and keeps max(1, s1 - 1) blocks in flight (transaction ids); each read is one page from its bank's NoC0 door.
// sp_rt_cyc: a lone DRAM read's round trip, cycles at AICLK f (GDDR 291878 case C, one source -> one door, n = 1:
// 500 / 505 / 526 / 550 / 583 cycles at 64 / 576 / 1088 / 2048 / 4096 B, the same from logical (1, 1) and (7, 3), at
// F_MEAS_GHZ; between the points linear in the page bytes). The door's fixed latency (DOOR_LAT_CYC at F_MEAS_GHZ) is
// GDDR-clock time (PIN-1: G_DOOR_NS), the rest AICLK cycles. [M]
double sp_rt_cyc(double page_bytes, double f_ghz) {
    static constexpr std::array<std::array<double, 2>, 5> RT{{{64, 500}, {576, 505}, {1088, 526}, {2048, 550}, {4096, 583}}};
    double rt = RT[0][1];
    if (page_bytes >= RT[4][0]) {
        rt = RT[4][1] + (page_bytes - RT[4][0]) * (RT[4][1] - RT[3][1]) / (RT[4][0] - RT[3][0]);
    } else {
        for (size_t i = 1; i < RT.size(); ++i) {
            if (page_bytes <= RT[i][0]) {
                const double a = std::max(0.0, (page_bytes - RT[i - 1][0]) / (RT[i][0] - RT[i - 1][0]));
                rt = RT[i - 1][1] + a * (RT[i][1] - RT[i - 1][1]);
                break;
            }
        }
    }
    return rt - noc::DOOR_LAT_CYC + noc::G_DOOR_NS * f_ghz;
}
// SPM5: the reader's own loop per K block of t tiles, Measured (SPM4 zones, Galaxy 291826 / QB2 291827: SP_ISS 301
// cycles at 4 tiles and 796 at 16, i.e. 136 + 41.25 a tile; SP_RSV 47; the rest of the loop (the barrier's poll exit,
// push, item bookkeeping) 112): 295 + 41.25 t [M]
constexpr double SP_LOOP_TILE = 41.25, SP_LOOP_BLK = 295.0;
// SPM7 (DESIGN 2.86): a posted output page's time at a door that is serving the weight reads: the page's own write time
// (noc::wr_door_cyc; N14: 45.8 cycles a 2 KB page alone) plus the GDDR bus's read / write turnaround the write forces
// between reads, SP_WR_TURN a written page. Measured: Galaxy 293319, glm_dn 8:4:1 (64 cores; the doors read-saturated:
// 227.4 us with an L1 output = 9088 weight pages a door x 33.8 cycles at 1.35 GHz, the priced door time) against the
// same plan with the DRAM output, 297.6 us: +94.8 k cycles for the 1152 written 2 KB pages a door, 82.3 a page, less
// N14's 45.8. [M]
constexpr double SP_WR_TURN = 36.5;
// SPM5 (DESIGN 2.86): the share of a door's one-stream page rate it keeps when it serves reads of several far streams
// (GDDR 291878 case F, one saturated door: 8 experts read at once, 484 / 320 pages apart, against one expert read in
// order: 34.1-35.9 vs 46.6-46.9 B/clk at 1088 B, 29.3-30.1 vs 31.9-32.0 at 576 B; the closed-page controller re-opens a
// GDDR bank another stream used within tRC, E: 68 cycles). A sparse door always serves several far streams (the groups'
// experts, and each expert's column parts drifting apart over K), so its page time is door_read_cycles / this share;
// between the two measured page sizes linear in the bytes, outside them the nearer one's. [M]
double sp_alias_share(double page_bytes) {
    constexpr double B0 = 576.0, S0 = 29.7 / 31.95, B1 = 1088.0, S1 = 35.0 / 46.75;
    const double a = std::clamp((page_bytes - B0) / (B1 - B0), 0.0, 1.0);
    return S0 + a * (S1 - S0);
}
// SPM6 (DESIGN 2.86): a sparse reader's period per K block at one door, cycles. The door and its S readers form a closed
// cycle of N = S a blocks (each reader keeps a blocks in flight). A block's cycle: its reader's loop, the read's round
// trip less the door's page (RT - dt), then the door's service of its tpb pages (D = tpb dt). The door is the queue: its
// service varies (far streams' GDDR row conflicts, GDDR case E / F); the reader's loop is a fixed instruction sequence,
// in the cycle as a delay, and bounds the period by itself. Exact MVA over n = 1 .. N (one queue, one delay); the
// reader's period S / X(N), at least its loop. (SPM5's MVA also queued the loop as an exponential station: glm 4:3:8 at
// 2516 cycles a block against 1592 measured, QB2 291827.)
// SPM7: wd, the door's time per block for the reader's posted output pages (they queue at the same door); zx, the
// reader's item boundary per block (the writer's phase, in the cycle as a delay, as the loop).
double sp_door_period(double S, double a, double tpb, double dt, double rt, double loop, double wd = 0.0, double zx = 0.0) {
    const int64_t N = std::max<int64_t>(1, int64_t(std::llround(S * a)));
    const double D = tpb * dt + wd, Z = std::max(0.0, rt - dt) + loop + zx;
    double q = 0.0, X = 0.0;
    for (int64_t n = 1; n <= N; ++n) {
        const double r = D * (1.0 + q);
        X = double(n) / (Z + r);
        q = X * r;
    }
    return std::max(loop, S / X);
}

// SPM4: a sparse core's reads per DRAM bank. A DRAM-interleaved expert's tile (e Kt + k) Nt + n sits in bank
// ((e Kt + k) Nt + n) mod 8; the expert e only rotates the bank labels, so per column part x (columns [x pcn, (x + 1)
// pcn)) the multiset of tiles per bank over an item and per K block is the expert's. An expert of a weight
// height-sharded by expert (bpb > 0) sits in one bank: all of a core's tiles of an item.
// SPM6 (DESIGN 2.86): per bank b: blk[b] the worst column part's tiles of bank b in one K block, parts[b]
// the column parts that read bank b (an expert of a weight sharded by expert: one bank, every bank alike).
struct SpBankPat {
    std::array<double, 8> blk{};
    std::array<double, 8> parts{};
};
SpBankPat sp_bank_pattern(int64_t Kt, int64_t Nt, int64_t pcn, int64_t ibw, bool one_bank) {
    SpBankPat r;
    if (one_bank) {
        r.blk.fill(double(ibw * pcn));
        r.parts.fill(double(Nt / pcn));
        return r;
    }
    for (int64_t x = 0; x < Nt / pcn; ++x) {
        std::array<bool, 8> seen{};
        for (int64_t kb = 0; kb < Kt / ibw; ++kb) {
            std::array<int64_t, 8> blk{};
            for (int64_t h = 0; h < ibw; ++h) {
                for (int64_t w = 0; w < pcn; ++w) {
                    const int64_t b = ((kb * ibw + h) * Nt + x * pcn + w) % 8;
                    ++blk[size_t(b)];
                    seen[size_t(b)] = true;
                }
            }
            for (size_t b = 0; b < 8; ++b) {
                r.blk[b] = std::max(r.blk[b], double(blk[b]));
            }
        }
        for (size_t b = 0; b < 8; ++b) {
            r.parts[b] += seen[b] ? 1.0 : 0.0;
        }
    }
    return r;
}
// SPM6 (DESIGN 2.86): the row-11 coupling's placement shares. NoC0 routes a read response X first along the door's row,
// then Y. Doors (0, 11) (bank 0) and (9, 11) (bank 4) share row 11: a bank-4 response to a reader west of x = 9 wraps
// through (0, 11), where bank 0's door injects its own responses onto the same east link; a bank-0 response to a reader
// east of x = 9 passes (9, 11) the same way. p4: the share of bank 4's pages read by cores at x < 9 (through door 0's
// router), p0: the share of bank 0's pages read by cores at x > 9 (through door 4's router). The program's placement
// (mm2d_program.cpp build_sparse_program): mc, part x of group g at ((g % gpr) s + s - 1 - x, g / gpr), gpr = gx / s;
// else core i = g s + x row-major; on the model columns (HRV2, hw::model_columns: no harvest dependence). Group g takes
// the items of rank g (mod G): (A - g + G - 1) / G of A active ones.
std::pair<double, double> sp_row11_shares(int64_t gx, int64_t Kt, int64_t Nt, int64_t pcn, int64_t G, bool mc, int64_t A) {
    const int64_t s = Nt / pcn, gpr = std::max<int64_t>(1, gx / s);
    const auto px = hw::model_columns(uint32_t(gx));
    std::vector<std::array<double, 8>> per(static_cast<size_t>(s));
    for (int64_t x = 0; x < s; ++x) {
        per[size_t(x)].fill(0.0);
        for (int64_t k = 0; k < Kt; ++k) {
            for (int64_t w = 0; w < pcn; ++w) {
                per[size_t(x)][size_t((k * Nt + x * pcn + w) % 8)] += 1.0;
            }
        }
    }
    double b4 = 0.0, b4w = 0.0, b0 = 0.0, b0e = 0.0;
    for (int64_t i = 0; i < s * G; ++i) {
        const int64_t x = i % s, g = i / s;
        const double items = g < A ? double((A - g + G - 1) / G) : 0.0;
        const int64_t lx = mc ? (g % gpr) * s + (s - 1 - x) : i % gx;
        const int cx = px[size_t(std::min<int64_t>(lx, int64_t(px.size()) - 1))];
        b4 += items * per[size_t(x)][4];
        b4w += cx < 9 ? items * per[size_t(x)][4] : 0.0;
        b0 += items * per[size_t(x)][0];
        b0e += cx > 9 ? items * per[size_t(x)][0] : 0.0;
    }
    return {b4 > 0.0 ? b4w / b4 : 0.0, b0 > 0.0 ? b0e / b0 : 0.0};
}
// SPM6 (DESIGN 2.86): the share of its rate a door delivers when all 8 doors serve deep reader queues at once on one
// static request VC (the sparse reader's), from GDDR 291878 case H4 (32 sources, source c -> bank c % 8, both door
// columns; class H): delivered / the sources' demand at n reads in flight per (source, door), 1088 B:
// - bank 0's door (0, 11): 29.0 / 32.7, 27.4 / 41.2, 27.5 / 41.6 at n 4 / 8 / 15 (the row-11 coupling, ISR-1: there
//   every bank-4 response passed its router; H2, the west column alone, loses nothing), so with a share p of the other
//   door's responses passing, the door loses p of that (the link's time share); bank 4's door the same with p0 (the same
//   router arrangement at (9, 11); not measured on its own);
// - banks 1 / 2 / 3 (the west column's one-VC request head-of-line, past DOOR_RD + REQ_VC_BUF requests queued a door):
//   33.2 / 41.2 / 41.2 of 41.2 at n 8, 32.3 / 34.4 / 40.9 of 41.6 at n 15, none at n 4.
// The loss is the requests' (a queue of request headers, not of bytes): a share of the door's rate at any page size.
// (H4's 576 B runs show none because their sources never queued: 21.8-22.0 B/clk of demand under the door's 32.)
// Below the first lossy depth 1; between the measured depths linear in n; beyond 15 the n 15 share.
double sp_door_share(int bank, double n, double p_pass) {
    struct Pt {
        double n, f;
    };
    static const std::array<std::array<Pt, 4>, 4> H{{{{{2, 1.0}, {4, 29.0 / 32.7}, {8, 27.4 / 41.2}, {15, 27.5 / 41.6}}},
                                                     {{{4, 1.0}, {8, 33.2 / 41.2}, {15, 32.3 / 41.6}, {15, 32.3 / 41.6}}},
                                                     {{{8, 1.0}, {8, 1.0}, {15, 34.4 / 41.6}, {15, 34.4 / 41.6}}},
                                                     {{{8, 1.0}, {8, 1.0}, {15, 40.9 / 41.6}, {15, 40.9 / 41.6}}}}};
    const int row = bank == 4 ? 0 : bank;
    if (row > 3) {
        return 1.0;
    }
    const auto& h = H[size_t(row)];
    double f = h[3].f;
    if (n < h[0].n) {
        f = 1.0;
    } else if (n < h[3].n) {
        for (size_t i = 1; i < h.size(); ++i) {
            if (n < h[i].n) {
                const double a = std::clamp((n - h[i - 1].n) / std::max(1e-9, h[i].n - h[i - 1].n), 0.0, 1.0);
                f = h[i - 1].f + a * (h[i].f - h[i - 1].f);
                break;
            }
        }
    }
    const double share = (bank == 0 || bank == 4) ? std::clamp(p_pass, 0.0, 1.0) : 1.0;
    return 1.0 - share * (1.0 - f);
}
}  // namespace

static std::optional<std::pair<double, Chunk>> plan_sparse_door(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const SparseShape& sp, const std::string& dtype, const std::string& fid,
    Io io, std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw) {
    const double f = clk::price_clock(), fk = f * 1e3;  // CLK: F_MAX unless pinned
    const int64_t ncores = int64_t(grid.first) * grid.second;
    const double atb = double(kw.atb), ocb = double(kw.ocb);
    const int64_t T = sp.items, A = std::max<int64_t>(1, std::min<int64_t>(sp.nnz ? sp.nnz : sp.items, T));
    if (T <= 0) {
        return std::nullopt;
    }
    // SPM2: th-row activation / output tiles (tt-metal's tiny tiles): the caller's atb / ocb are th-row pages, the fp32
    // partials th x 32 x 4 B, and the pair cycles hw::mm_pair_cycles' at th (matmul_block: no row loop below 32 rows)
    const uint32_t th = sp.th ? sp.th : 32;
    // SPM7-T16 (DESIGN 2.87): experts in 32x16 tiles (kw.tw 16; 32-row activation tiles only): Nt counts 32x16 pages,
    // w_tb is the page's DRAM-aligned bytes, the output / partials tiles [32, 16] (kw.ocb carries the half page, as the
    // dense 2D price), the pair on the in1 32x16 MOP (matmul_block, NAT8's tw-aware pair price)
    const double ptb = double(th) * double(kw.tw) * 4.0;
    const Fidelity fid_e = fid == "HiFi4" ? Fidelity::HiFi4 : (fid == "HiFi2" ? Fidelity::HiFi2 : Fidelity::LoFi);
    // SPM2: an L1 weight sharded over cores (l1shr x l1shc tiles per shard of the [E K, N] tile matrix): an expert's
    // tiles on one shard core are at most min(Kt, shr) x min(Nt, shc), and one shard holds tiles of at most
    // ceil((shr - 1) / Kt) + 1 experts (shr / Kt when its rows are whole experts), so the busiest shard core serves at
    // most min(A, that) active experts' tiles (the mask is runtime data: the bound, as the DRAM banks' below)
    const bool l1sh = kw.l1b && kw.l1shr && kw.l1shc;
    const int64_t sh_rows = int64_t(kw.l1shr), sh_cols = int64_t(kw.l1shc);
    const int64_t sh_exp = !l1sh ? 0
                           : (sh_rows % int64_t(Kt) == 0 || int64_t(Kt) % sh_rows == 0)
                               ? std::max<int64_t>(1, sh_rows / int64_t(Kt))
                               : (sh_rows - 1) / int64_t(Kt) + 2;
    const int64_t sh_tiles = !l1sh ? 0 : std::min<int64_t>(Kt, sh_rows) * std::min<int64_t>(Nt, sh_cols);
    // startup: the mask pages (or the index row) and the in1 reader-writer's scan (the in0 sender's, without zero
    // fill, is no longer). Indexed: every item visited once by the index loop (SP_SCAN each).
    const double pages = sp.mask_pages ? double(sp.mask_pages) : 1.0;
    const double scan_cyc = sp.indexed      ? double(T) * SP_SCAN
                            : sp.zero_fill ? double(T) * SP_SCAN
                                           : double(A) * SP_SCAN + double(T - A) / 2.0 * SP_ZW;
    // (PIN-1: the latencies at the call's clock, noc::at_clock_us)
    const double L_L1 = noc::at_clock_us(C::L_PAGE_L1, 0.0, fk / 1e3);
    const double L_DRAM = noc::at_clock_us(C::L_PAGE_DRAM, noc::G_DOOR_NS, fk / 1e3);
    const double L_IN1 = noc::at_clock_us(C::L_RD_IN1, noc::G_DOOR_NS, fk / 1e3);
    const double mask_us = (sp.mask_l1 ? L_L1 : L_DRAM) + (pages * double(sp.page_bytes) / C::LINK_B_CLK + scan_cyc) / fk;
    const double sp_cb = double(sparse_scratch_bytes(uint32_t(pages), sp.page_bytes, uint32_t(T), false)) +
                         double(sparse_scratch_bytes(uint32_t(pages), sp.page_bytes, uint32_t(T), true));
    const int64_t KtNt = int64_t(Kt) * Nt;
    const bool frd_on = debug::get_or("SP_FASTRD", "0") == "1";
    // SPM5 (DESIGN 2.86): a DRAM weight's door page time (GDDR 291878 case D: one door delivers min(its sources' demand,
    // B / door_read_cycles(B, f, 1)), 46.6-47.1 B/clk at 1088 B, 31.7-32.2 at 576) and a lone read's round trip
    const double sp_dt = noc::door_read_cycles(double(w_tb), fk / 1e3, 1) / sp_alias_share(double(w_tb));
    const double sp_rt = sp_rt_cyc(double(w_tb), fk / 1e3);
    // SPM7: a posted output page's door time among the weight reads (its write and the bus turnaround, SP_WR_TURN)
    const double sp_wdt = noc::wr_door_cyc(ocb) + SP_WR_TURN;
    std::optional<std::pair<double, Chunk>> best;
    // SPM: the resident activation (amm_sparse AMM_SP_RES): items that share an in0 batch (b-sparse: the experts of one
    // activation row block, sp.in0_rows rows) read it once; the in0 CB holds the whole row block (nb slots, one per K
    // block) and the next item of the same row replays the slots (no read). A core's items span at most
    // min(q, in0_rows) rows.
    const int res_max = sp.in0_rows ? 1 : 0;
    // SPM2: debug hook SP_FORCE = "pcn:G:ibw:res:mc:s1:vc" ("*" any): only the matching candidates (a device sweep's A /
    // B; the minimax-regret rule then picks among them); SPM4: vc 1 the weight reads on static VC bank & 3
    struct SpForce {
        int64_t v[5] = {-1, -1, -1, -1, -1};
        int64_t s1 = 0;
        int64_t vc = -1;
        bool ok(int64_t pcn, int64_t G, int64_t ibw, int res, int mc) const {
            const int64_t c[5] = {pcn, G, ibw, res, mc};
            for (int i = 0; i < 5; ++i) {
                if (v[i] >= 0 && v[i] != c[i]) {
                    return false;
                }
            }
            return true;
        }
    } spf;
    if (const auto f = debug::get("SP_FORCE"); f && !f->empty()) {
        size_t p = 0;
        for (int i = 0; i < 7 && p <= f->size(); ++i) {
            const size_t e = std::min(f->find(':', p), f->size());
            const std::string t = f->substr(p, e - p);
            if (!t.empty() && t != "*") {
                (i < 5 ? spf.v[i] : i == 5 ? spf.s1 : spf.vc) = std::stoll(t);
            }
            p = e + 1;
        }
        spf.s1 = std::clamp<int64_t>(spf.s1, 0, 15);  // (the kernel's transaction ids)
    }
    // nnz unknown (ttnn's nnz=None): the mask is runtime data, so the pick minimises the worst ratio to the best plan
    // over active counts from one per mask row (A_lo) to every item (T): each candidate is priced at A_lo, their
    // geometric mean and T, and the one whose largest price / best-price-at-that-count is smallest wins (a minimax-regret
    // decision rule, no constant); the price reported is the upper bound (every item active). nnz known: its price.
    // (SPM6, DESIGN 2.86: an expected count needs the routing's top-k, which the planner does not have; the expected log
    // regret under a log-uniform count let A_lo's activation bytes pick glm_gu's multicast at 1.27x regret at 72 active.
    // g4_gu_dec's SPM5 regression to 1:2:8 was the reader's MVA period at A_lo, not this rule.)
    const int64_t A_lo = std::min<int64_t>(T, std::max<int64_t>(1, int64_t(pages)));
    std::vector<int64_t> Avs{A};
    if (!sp.nnz && A_lo < A) {
        Avs = {A_lo, std::max<int64_t>(A_lo, std::min<int64_t>(A, int64_t(std::llround(std::sqrt(double(A_lo) * A))))), A};
    }
    struct Cand {
        Chunk ch;
        std::vector<double> p;
    };
    std::vector<Cand> cands;
    for (int64_t pcn = 1; pcn <= int64_t(Nt); ++pcn) {
        if (Nt % pcn) {  // (SPM: any divisor: a prime Nt (gpt-oss 23) keeps pcn = Nt; the CB budget bounds it)
            continue;
        }
        const int64_t s = Nt / pcn;
        for (int64_t G = 1; G <= std::min<int64_t>(T, ncores / s); ++G) {
            const int64_t q = (A + G - 1) / G, cores = s * G;
            for (int64_t ibw = 1; ibw <= int64_t(Kt); ++ibw) {
                if (Kt % ibw || ibw > 16) {
                    continue;
                }
                const int64_t nb = Kt / ibw;
                // SPM2: the weight's read-ahead slots (sparse_in1_slots; SP_FORCE's s1 for a sweep), within the CBs
                const int64_t s1_want = (spf.s1 > 0 && nb * q > 1) ? spf.s1
                                                                  : sparse_in1_slots(uint32_t(nb * q), uint32_t(ibw * pcn));
                // SPM2: the activation multicast (mc): each group's first core reads, the s - 1 others receive along
                // its row segment (groups of s cores on rows of gx: G <= (gx / s) gy)
                const int mc_max = (s > 1 && s <= int64_t(grid.first) &&
                                    G <= (int64_t(grid.first) / s) * int64_t(grid.second)) ? 1 : 0;
                for (int mc = 0; mc <= mc_max; ++mc) {
                // (res first: tied prices keep the first candidate, and the resident activation is the measured
                // preference at a tie: Galaxy 290514's forced-plan sweep, DESIGN 2.43 R1 round 3)
                for (int res = res_max; res >= 0; --res) {
                if (!spf.ok(pcn, G, ibw, res, mc)) {
                    continue;
                }
                const int64_t s0 = res ? nb : (nb * q > 1 ? 3 : 1);  // (the in0 sender's slots)
                for (int64_t sh = 1; sh <= int64_t(Mt); ++sh) {
                    if (Mt % sh) {
                        continue;
                    }
                    int64_t sw = 0;
                    for (int64_t d = 1; d <= pcn; ++d) {
                        if (pcn % d == 0 && sh * d <= 4) {
                            sw = d;
                        }
                    }
                    if (!sw) {
                        continue;
                    }
                    // CBs as plan_batched (the resident activation: its whole row block), plus each reader's mask
                    // scratch (build_sparse_program, sparse_scratch_bytes) and one zero tile for the fill
                    // (SPM: the indexed bias, two items' bias rows and the bias pass's fp32 scratch)
                    const double cb_rest = double(Mt * ibw * s0) * atb + double(Mt * pcn) * (ocb + ptb) + sp_cb +
                                           (sp.zero_fill ? ocb : 0.0) +
                                           (kw.bias ? double(2 * pcn * kw.bias_tb) + double(sh * sw) * ptb : 0.0);  // (SPM4: th-row scratch)
                    const double slot_b = double(pcn * ibw * w_tb);
                    const int64_t s1_fit = slot_b > 0 ? int64_t((double(budget) - cb_rest) / slot_b) : s1_want;
                    const int64_t s1 = std::min<int64_t>(s1_want, s1_fit);
                    if (s1 < std::min<int64_t>(s1_want, 3)) {
                        continue;
                    }
                    const double nreq1 = double(ibw * pcn);
                    // an L1 weight's request is an L1 page read (C_PG_L1, as plan_batched's NWT R3)
                    // SPM5 (DESIGN 2.86): a DRAM weight's block lands when its busiest door has served it: the door
                    // serves its S readers' requests in turn (S = the column parts that read the bank x the groups
                    // reading at once; an expert of a weight sharded by expert sits in one bank, bpb experts a bank), so
                    // a block alone waits RT + (tpb - 1) S dt for its tpb tiles there, and with a blocks in flight each
                    // block's tiles queue behind the a - 1 earlier blocks of every reader: per block (RT + (a tpb - 1) S
                    // dt) / a (Little's law over the reader's a blocks). The block also costs the reader's loop; the first
                    // block lands alone (once per core, below). The groups reading at once: min(G, active items).
                    const SpBankPat pat = kw.l1b ? SpBankPat{} : sp_bank_pattern(int64_t(Kt), int64_t(Nt), pcn, ibw, kw.bpb > 0);
                    const double loop1 = SP_LOOP_BLK + nreq1 * SP_LOOP_TILE;
                    const double ahead = double(std::max<int64_t>(1, std::min<int64_t>(15, s1 - 1)));
                    struct In1 {
                        double iss = 0.0, blk = 0.0, first = 0.0;  // us: the reader's period, with the link, the first block
                        double dt = 0.0;                           // cycles: the slowest door's page time (SPM6)
                    };
                    auto in1_at = [&](int64_t Av, double zx, double wpb) {
                        In1 r;
                        if (kw.l1b) {
                            r.iss = (C::C_ISS1_BLK + nreq1 * C::C_PG_L1) / fk;
                        } else {
                            const int64_t conc = std::min<int64_t>({G, std::max<int64_t>(1, Av), kw.bpb > 0 ? int64_t(kw.bpb) : G});
                            // SPM6 (DESIGN 2.86): each door at its page time under the all-doors-busy law (sp_door_share:
                            // the row-11 coupling at this placement's shares, the west column's request head-of-line),
                            // the reader's period its slowest door's; n = the reader's reads in flight to that door
                            const auto [p4, p0] = kw.bpb > 0 ? std::pair<double, double>{0.0, 0.0}
                                                             : sp_row11_shares(int64_t(grid.first), int64_t(Kt), int64_t(Nt), pcn, G, mc != 0, Av);
                            double iss = 0.0, first = 0.0;
                            for (int b = 0; b < 8; ++b) {
                                if (pat.blk[size_t(b)] <= 0.0) {
                                    continue;
                                }
                                const double S = pat.parts[size_t(b)] * double(conc);
                                const double dt = sp_dt / sp_door_share(b, ahead * pat.blk[size_t(b)], b == 0 ? p4 : p0);
                                iss = std::max(iss, sp_door_period(S, ahead, pat.blk[size_t(b)], dt, sp_rt, loop1, wpb * sp_wdt, zx));
                                first = std::max(first, sp_rt + (pat.blk[size_t(b)] - 1.0) * S * dt);
                                r.dt = std::max(r.dt, dt);
                            }
                            r.iss = iss / fk;
                            r.first = std::max(loop1, first) / fk;
                        }
                        r.blk = std::max(r.iss * fk, nreq1 * double(w_tb) / C::LINK_B_CLK) / fk;
                        return r;
                    };
                    const double in0_rd_us = (io.din ? std::max(C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1,
                                                                double(Mt * ibw) * atb / C::LINK_B_CLK)
                                                     : C::C_ISS0_BLK + double(Mt * ibw) * C::C_PG_L1) / fk;
                    // SPM2: with the multicast the sender's block also costs its loop and the row multicast (data
                    // reservation + flag, then per linked 16 KB packet: MC_COL_A / MC_COL_PKT, measured), overlapped
                    // with the next block's read (three slots)
                    const double mc_us = mc ? (C::C_LOOP0 + C::MC_COL_A +
                                               C::MC_COL_PKT * std::ceil(double(Mt * ibw) * atb / 16384.0)) / fk
                                            : 0.0;
                    const double in0_us = std::max(in0_rd_us, mc_us);
                    const double cyc =
                        th == 32 ? internal::eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, kw.dst16, kw.mmb, kw.tw)  // CMO
                                 : hw::mm_pair_cycles(th, uint32_t(sh), uint32_t(sw), fid_e, w_tb, uint32_t(ibw), false);
                    const double comp_us = (double(Mt * pcn * ibw) * cyc + internal::c_blk(sh * sw, nb, false)) / fk;
                    const double act_us = double(Mt * pcn) * std::abs(act_cyc) / fk;
                    const double out_us = double(Mt * pcn) * ocb / (C::LINK_B_CLK * fk);
                    // SPM: the indexed bias: each item's bias row read (pcn tiles: their issue, one barrier's latency)
                    // and the last block's bias pass per subblock (mm2d_compute AMM_BIAS, bias_sub_cycles)
                    const double bias_us = kw.bias ? (double(pcn) * C::C_REQ1_ALONE / fk + L_IN1 +
                                                      double((Mt / sh) * (pcn / sw)) * bias_sub_cycles(double(sh * sw)) / fk)
                                                   : 0.0;
                    const double tail = comp_us + act_us + out_us + bias_us;
                    const double lat0 =
                        mask_us + std::max(io.din ? L_DRAM : L_L1, kw.l1b ? L_L1 : L_IN1);
                    // SPM7 (DESIGN 2.86): the item boundary (Galaxy 293319 zones, glm_dn). amm_sp_in1rw.cpp writes item j's
                    // output after it pushes item j + 1's first weight block, and pushes no block while it writes. The
                    // compute's last K block of an item reloads the partials (reload_cycles, as the dense model) and packs
                    // the output subblock by subblock; the writer writes and flushes each subblock as it lands (C_WPG a
                    // page, posted or L1). From the push of item j's last block, the next push (item j + 1's second block)
                    // comes after the last block's compute, its reload and the subblocks' writes, chained (max(the last
                    // pack + one write, the first pack + nsub writes)), then one reader loop. So an item takes nb - 1
                    // normal blocks plus that chain: x = chain - one normal block beyond nb normal blocks. That is the
                    // reader's own path; at a door-bound period the door serves the other readers meanwhile (x is in the
                    // MVA's cycle as a delay, per block).
                    const double tc = comp_us * fk;
                    const double rl_c = nb >= 2 ? reload_cycles(int64_t(Mt) * pcn, kw.dst16) : 0.0;
                    const int64_t nsub = (int64_t(Mt) / sh) * (pcn / sw);
                    const double wsub = C::C_WPG * double(sh * sw) * ocb / 2048.0;
                    const double chain = std::max(tc + rl_c + wsub, (tc + rl_c) / double(nsub) + double(nsub) * wsub);
                    const double loop_c = kw.l1b ? C::C_ISS1_BLK + nreq1 * C::C_PG_L1 : loop1;
                    const double own_c = std::max({loop_c, in0_us * fk, tc}), own_rep_c = std::max(loop_c, tc);
                    const double xb = std::max(0.0, chain - own_c), xb_rep = std::max(0.0, chain - own_rep_c);
                    // amm_sp_in1rw.cpp writes the zero tiles while it would wait (a read barrier, the next output
                    // subblock): the fill costs nothing until it outgrows those waits; then the writer's own work
                    // bounds the core: its outgoing link (every output and zero tile) plus its weight reads' issue
                    // KRN (DESIGN.md 2.41): a posted DRAM output closes with the writer's fence, once per core, one
                    // read per bank written
                    // the price at Av active items (the rest zero-filled when the output is expanded)
                    auto price = [&](int64_t Av) {
                        const int64_t Zv = sp.zero_fill ? T - Av : 0;
                        const int64_t qv = (Av + G - 1) / G, zqv = (Zv + G - 1) / G;
                        // SPM7: the core's posted output pages per K block at its busiest bank (zeros included)
                        const double wpb = io.dout && qv > 0 ? double((qv + zqv) * Mt * pcn) * sp.out_share / double(qv * nb) : 0.0;
                        const In1 i1 = in1_at(Av, xb / double(nb), wpb);
                        const double blk = std::max({i1.blk, in0_us, comp_us});
                        const double blk_rep = std::max(i1.blk, comp_us);  // a replayed activation block: no read
                        // SPM7: an item at its door-bound blocks or its own path (nb normal blocks + the boundary x)
                        const double item = std::max(double(nb) * blk, (double(nb) * own_c + xb) / fk);
                        const double item_rep = std::max(double(nb) * blk_rep, (double(nb) * own_rep_c + xb_rep) / fk);
                        const int64_t rv = res ? std::min<int64_t>(qv, sp.in0_rows) : qv;
                        const double wtiles = double((qv + zqv) * Mt * pcn);
                        const double fen = posted_out(io, io.dout) && wtiles > 0
                                               ? noc::fence_cyc(int(std::min(8.0, wtiles))) / fk
                                               : 0.0;
                        // (SPM5: plus the first block's landing, once per core: the reader's pipeline fill)
                        const double core = std::max({lat0 + double(rv) * item + double(qv - rv) * item_rep +
                                                          double(qv) * (act_us + bias_us),
                                                      lat0 + double(qv + zqv) * out_us + double(qv * nb) * i1.iss}) +
                                            (qv > 0 ? i1.first : 0.0) + fen;
                        // the activation rows read: every item's on each of the s column parts, or (resident) each
                        // group's rows once (the groups that get an item, at most min(q, in0_rows) rows each)
                        const double in0_reads = res ? double(std::min<int64_t>(G, Av)) * double(rv) : double(Av);
                        const double dram_b = (io.din ? in0_reads * Mt * Kt * atb * (mc ? 1 : s) : 0.0) +
                                              (io.dout ? double(Av + Zv) * Mt * Nt * ocb : 0.0) +
                                              (kw.bias ? double(Av) * Nt * double(kw.bias_tb) : 0.0);
                        // the busiest bank's weight pages (see above), then the spread activation / output bytes
                        const double wbank = kw.l1b  ? 0.0
                                             : kw.bpb ? double(std::min<int64_t>(Av, kw.bpb)) * double(KtNt)
                                                      : double(Av) * double((KtNt + 7) / 8);
                        // (SPM2: the output's pages at its busiest bank's share, sp.out_share: 1 / 8 interleaved)
                        const double out_b = io.dout ? double(Av + Zv) * Mt * Nt * ocb : 0.0;
                        // (SPM5: the weight pages at the door's page time, sp_dt; the rest at the channel's rate)
                        // SPM7 (DESIGN 2.86): the busiest bank's NoC0 door serves its weight pages and the output's posted
                        // pages (sp_wdt each: the write and the bus turnaround among the reads); its channel carries every
                        // byte of the bank (the weight, the output, the activation reads through the NoC1 door) at the
                        // channel's rate. The two overlap: the bank's time is the larger (Galaxy 293319 glm_dn 8:4:1 with
                        // an L1 output: 227.4 us measured, the door's 228 priced, the channel's 225).
                        const double door_us = (wbank * std::max(sp_dt, i1.dt) + out_b / ocb * sp.out_share * sp_wdt) / fk;
                        const double chan_us = (wbank * double(w_tb) + (dram_b - out_b) / 8.0 + out_b * sp.out_share) / (C::CH_PG_GBPS * 1e3);
                        const double dram_us = std::max(door_us, chan_us);
                        // an L1 weight's banks serve its pages one read at a time (plan_batched's serve_w_us); SPM2:
                        // sharded over cores, the busiest shard core's active experts' tiles
                        const double svc = (double(noc::T_SVC_L1) + double(noc::flits(double(w_tb)))) / fk;
                        const double serve_w_us =
                            !kw.l1b ? 0.0
                            : l1sh  ? std::max(double(Av) * double(KtNt) / double(kw.l1b),
                                               double(std::min<int64_t>(Av, sh_exp) * sh_tiles)) * svc
                                    : double(Av) * double(KtNt) / double(kw.l1b) * svc;
                        // SPM6 (DESIGN 2.86): an L1 activation's serve. Each page an item reads is read by every one of
                        // the s column parts (res 0: for every item of its row; res 1: once per group, the row resident;
                        // mc: by the group's sender only), from the L1 bank that holds it, one read at a time: the L1
                        // target service then the response's flits (noc::T_SVC_L1 + flits, as serve_w_us above and
                        // plan_batched's serve_us). The read rows' pages spread over the grid's banks (interleaved) or
                        // sit in_mh x in_kw on a shard core (sharded).
                        double serve_a_us = 0.0;
                        if (!io.din) {
                            const int64_t rows = sp.in0_rows ? std::min<int64_t>(int64_t(sp.in0_rows), Av) : Av;
                            const int64_t per_row = sp.in0_rows ? (Av + int64_t(sp.in0_rows) - 1) / int64_t(sp.in0_rows) : 1;
                            const double readers = double(mc ? 1 : s) * double(res ? std::min<int64_t>(G, per_row) : per_row);
                            const double pages = double(rows) * double(Mt) * double(Kt);
                            const double on_bank = io.in_mh ? std::min(pages, double(io.in_mh) * double(io.in_kw ? io.in_kw : Kt))
                                                            : std::ceil(pages / double(ncores));
                            serve_a_us = on_bank * readers * (double(noc::T_SVC_L1) + double(noc::flits(atb))) / fk;
                        }
                        return period(std::max({core, dram_us + lat0 + tail, serve_w_us + lat0 + tail, serve_a_us + lat0 + tail}),
                                      uint32_t(cores), fk / 1e3);
                    };
                    std::vector<double> pv;
                    for (const int64_t Av : Avs) {
                        pv.push_back(price(Av));
                    }
                    const double t = pv.back();  // the price at A (every item when nnz is unknown)
                    {
                        Chunk ch;
                        ch.cfg.grid_x = uint32_t(s);
                        ch.cfg.grid_y = uint32_t(G);
                        ch.cfg.cores = uint32_t(cores);
                        ch.cfg.pcm = Mt;
                        ch.cfg.pcn = uint32_t(pcn);
                        ch.cfg.ibw = uint32_t(ibw);
                        ch.cfg.sh = uint32_t(sh);
                        ch.cfg.sw = uint32_t(sw);
                        ch.cfg.l1acc = nb > 2;
                        ch.cfg.Mt = Mt;
                        ch.cfg.Nt = Nt;
                        ch.cfg.budget = budget;
                        ch.cfg.bq = uint32_t(q);  // the most active items a group can get (the upper bound's)
                        ch.cfg.bg = uint32_t(G);
                        ch.cfg.sp_res = res != 0;
                        ch.cfg.sp_s1 = uint32_t(s1);
                        ch.cfg.sp_mc = mc != 0;
                        ch.cfg.sp_vc = (!kw.l1b && !kw.bpb && spf.vc > 0) ? uint32_t(std::min<int64_t>(spf.vc, 2)) : 0u;  // SPM4: forced only
                        ch.cfg.sp_frd = frd_on && !kw.l1b && !kw.bpb;    // SPM4: hook SP_FASTRD=1 (A / B until measured)
                        ch.Mt = Mt;
                        ch.Nt = Nt;
                        ch.t_us = t;
                        cands.push_back(Cand{ch, std::move(pv)});
                    }
                }
                }  // res
                }  // mc
            }
        }
    }
    if (cands.empty()) {
        return best;
    }
    std::vector<double> lo(Avs.size(), 0.0);
    for (size_t i = 0; i < Avs.size(); ++i) {
        lo[i] = cands[0].p[i];
        for (const auto& c : cands) {
            lo[i] = std::min(lo[i], c.p[i]);
        }
    }
    double best_r = 0.0;
    for (const auto& c : cands) {  // (in generation order: ties keep the first, as the other planners)
        double r = 0.0;
        for (size_t i = 0; i < Avs.size(); ++i) {
            r = std::max(r, c.p[i] / lo[i]);
        }
        if (!best || r < best_r * (1 - TIE) || (r <= best_r * (1 + TIE) && c.p.back() < best->first * (1 - TIE))) {
            best_r = r;
            best = std::make_pair(c.p.back(), c.ch);
        }
    }
    return best;
}

// SPM10 (DESIGN 2.91): sparse_matmul's plan. Two laws price the sparse program: the head's (SPM4,
// spm4::plan_sparse_spm4: the reader's landing per K block at the door's page time, no door queue loss) and the door
// law (SPM5-7, plan_sparse_door: each door's MVA with GDDR 291878 H4's all-doors-busy shares, the item boundary).
// Measured against each other on Galaxy (295533 / 295762 / 296779, 34 cells where they pick differently), the door
// law's pick is slower than the head's on 19 cells (1.015-1.50) and faster on 15 (0.74-0.99), and neither law, nor the
// door law with the doors' aggregate cap (DOOR5: 0.335 pages / cycle at 576 B) or the reader's mean bank demand, orders
// those pairs (DESIGN 2.91: 27-36 of 76 measured plan pairs misordered by > 1 %, the head's law 31, the door law 33).
// So the plan stays in the head's family, which every measurement puts at or under tt-metal, except where the head's
// law is missing a mechanism the door law prices: a head plan whose reader keeps more reads in flight at one door than
// the door holds plus its request buffer (DOOR_RD + REQ_VC_BUF = 24: GDDR 291878 case H, no loss up to 24 queued a
// door, head-of-line loss beyond it; the head's law has no such loss). There the door law's plan (sp2_th1 / th16 /
// glx_th16 on Galaxy: 0.907 / 0.972 / 0.747 of the head's plan). 32x16 experts (SPM7-T16) have only the door law. The
// reads in flight: the reader's read-ahead (min(15, s1 - 1) blocks, amm_sp_in1rw.cpp's transaction ids) x its K block's
// tiles at its busiest bank.
std::optional<std::pair<double, Chunk>> plan_sparse(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const SparseShape& sp, const std::string& dtype, const std::string& fid,
    Io io, std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw) {
    if (kw.tw != 32) {
        return plan_sparse_door(Mt, Kt, Nt, sp, dtype, fid, io, grid, budget, w_tb, act_cyc, kw);
    }
    auto h = spm4::plan_sparse_spm4(Mt, Kt, Nt, sp, dtype, fid, io, grid, budget, w_tb, act_cyc, kw);
    if (!h || kw.l1b) {
        return h ? h : plan_sparse_door(Mt, Kt, Nt, sp, dtype, fid, io, grid, budget, w_tb, act_cyc, kw);
    }
    const auto& c = h->second.cfg;
    const SpBankPat pat = sp_bank_pattern(int64_t(Kt), int64_t(Nt), int64_t(c.pcn), int64_t(c.ibw), kw.bpb > 0);
    const double blk = *std::max_element(pat.blk.begin(), pat.blk.end());
    const double ahead = double(std::max<int64_t>(1, std::min<int64_t>(15, int64_t(c.sp_s1) - 1)));
    if (ahead * blk <= double(noc::DOOR_RD + noc::REQ_VC_BUF)) {
        return h;
    }
    auto d = plan_sparse_door(Mt, Kt, Nt, sp, dtype, fid, io, grid, budget, w_tb, act_cyc, kw);
    return d ? d : h;
}

}  // namespace ttnn::experimental::prim::automatmul::cost2d
