// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The shared first-principles data-movement model of a Blackhole die (port of _noc.py, N1): geometry and routes,
// request head-of-line blocking (N9 / N10), round-robin shares (N11 / N12), closed forms for reads / multicast /
// credits, max-min and port-fair link sharing, fabric streams (N7). Units: AICLK cycles, bytes, B/clk.
// Python's dict insertion order is kept wherever it decides an iteration (flows are given in order; results come back
// in that order). The transaction simulator (_noc.Sim) is not ported: no planner calls it.
//
// What it prices: no whole program, only the data-movement pieces the cost models (cost1d, cost2d, cost_bands*,
// ccl_model) assemble: the latency of one lone read or packet (lat_read, lat_oneway, mc_packet, credit_chain), the
// time one DRAM door spends per read or write (door_read_cycles, wr_door_cyc), the share of a door or link a flow gets
// when several contend (rr_shares, hol_waits, maxmin, maxmin_fill, rule_r), and routes / trees
// (route, mc_tree) the callers feed to those solvers.
// Structure: latencies are sums along the path (issue + NIU in / out + hops + service + flits: the pieces happen one
// after the other). Rates are minima over the resources a flow crosses (a flow is no faster than its slowest link,
// channel or door); the shares on one resource are max-min or round-robin splits of its capacity. door_read_cycles is
// a max of three floors (channel bytes, per-request floor, response flits), each a separate resource that can bind.
// Units: AICLK cycles, bytes, B/clk (bytes per AICLK cycle). The GDDR channel runs on its own clock, so its rate in
// B/clk is CH_GBPS / f (ch_bclk); everything else here is on AICLK and does not move with f. The clock solve
// (clock.hpp) is done by the callers; this file only takes f where a GDDR-clock term converts to cycles.
// Provenance: the constants are those of _noc.py's register REG (N1, 2026-11-24; the Python is in git history at
// 862a97114db, _pyref/_noc.py), each with its source there; DESIGN §2.18 records the decisions, and
// qwen38-mm-bw/fp_model/CONSTANTS_REGISTER.md §8 maps the older fitted constants each mechanism replaced.

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::noc {

using XY = std::pair<int, int>;

// constants register (values and sources: _noc.py)
// The physical NoC grid: a 17 x 12 torus of tiles (both NoCs). Spec: tt-isa-documentation BH Coordinates.md.
inline constexpr int GX = 17, GY = 12;
// Bytes per flit (512 bits). Spec: tt-isa-documentation BH NoC/README.md. DESIGN §1.3.
inline constexpr int FLIT = 64;
// One flit per cycle per one-way link and NoC, in B/clk. Spec: ISA NoC/README.md "Performance"; CAT NOC-1. DESIGN §1.3.
inline constexpr double LINK_B = 64.0;
// Largest packet payload: 16384 B = 256 data flits (+1 header). Spec: ISA Counters.md. DESIGN §1.3.
inline constexpr int PKT_MAX = 16384;
// First-flit latency pieces: NIU -> router ~5, router -> router 9 per hop, router -> NIU ~5 cycles.
// Spec: ISA NoC/README.md "Performance"; L_HOP also Measured: MEAS_dm s10.6 lone reads (A + 9 x hops on every
// geometry). DESIGN §2.18 N1 "Latency".
inline constexpr int L_INJ = 5, L_HOP = 9, L_EJ = 5;
// Target service of a lone read: L1 40 cycles; a DRAM target adds 132 (DRAM tile + GDDR access).
// Derived from Measured MEAS_dm s10.6 lone 2 KB reads (278 / 230 / 390 cycles same row / column / both) less issue 32,
// NIU in / out 2 x 10, 9 per hop and 33 flits (fits 122-129 +-4); DRAM - L1 at equal geometry 128-136 (ttsim
// NOC_DRAM_LATENCY 142). DESIGN §2.18 N1 "Latency".
inline constexpr int T_SVC_L1 = 40, T_SVC_DRAM_X = 132;
// One GDDR6 channel's service rate, GB/s on the GDDR clock (16 Gb/s x 32 bits = 64 nominal). Spec: DRM-1. Measured:
// MEAS_dm s10.6 46.9 B/clk at 1.35 GHz, DRM-2 63.4-63.7; IBW 267697 / 269155 one door alone 63.0-63.2 GB/s.
// DESIGN §1.4, §2.32 CMO round 4.
inline constexpr double CH_GBPS = 63.3;
// PWR (DESIGN.md 2.33 round 16; probe WRDOOR, exabox 273432 + repeat): a DRAM door ingests a write packet of fl flits
// (page bytes / 64 + the header) in WR_DOOR_PKT + WR_DOOR_FLIT x fl AICLK cycles: a per-packet cost that does not
// shrink with the page plus the flits at 48.7 B / clk. Held (round 16: two changed picks slower on 273557): the default
// is N14's 45.8 cycles per 2 KB page scaled by page bytes; debug hook WRDOOR=1 opts into the probe form (A / B only).
// FITTED: 4.22 / 1.315 are a least-squares fit over flits of the WRDOOR probe's one-door cycles per page (2048 / 1088 /
// 576 B, exabox 273432, QB2 p02t05; the repeat 273557 fits 3.83 + 1.321, pooled 4.01 + 1.319, sd 0.7 cycles). The
// affine form is the mechanism; the per-packet 4.22 is measured, its cause (NIU write response or the controller's
// per-request slot) is open. DESIGN §2.33 round 16 (PWR) and the DBK2 note "The held door is the code default".
inline constexpr double WR_DOOR_PKT = 4.22, WR_DOOR_FLIT = 1.315;
// Flits of one write packet: ceil(bytes / 64) data flits + 1 header flit. Spec: ISA NoC/README.md (packet = header +
// data flits). DESIGN §2.33 round 16.
inline double wr_flits(double page_bytes) { return double(int64_t((page_bytes + 63.0) / 64.0)) + 1.0; }
// True unless debug hook WRDOOR=1 (noc.cpp): the default write door is N14's 45.8 cycles per 2 KB page.
bool wr_door_legacy();
// AICLK cycles a DRAM door takes to ingest one write packet of page_bytes (noc.cpp: the two forms and their sources).
double wr_door_cyc(double page_bytes);
// (FIT2, DESIGN §2.48: REQ_A 5, the per-request channel occupancy of MEAS_dm s2 run A's affine fit (F), removed with
// its only reader door_share (never called). A door's time per read beyond the request's bytes is door_read_floor's:
// the measured per-read floor less the bytes at the channel rate, 0 from 576 B up.)
// the DRAM door read model shared by the 1D il read and the 2D strip read (_noc.door_read_cycles; CMO round 4)
// One door's floor per read request, cycles. Measured: IBW 269155, 576 B reads at 32.0-32.2 B/clk at 1.345 GHz
// (1088 B and up are byte-bound). DESIGN §2.32 CMO round 4.
inline constexpr double T_REQ_MIN = 18.0;
// PRV-10 (DESIGN §2.42): one door's time per read at saturation by request size, cycles. Measured: exabox 285773
// (qb2-120-p03t06 d0, one door = bank 2, 16 readers x 15 in flight, NoC0, AICLK cycles): 64 / 256 / 576 / 1088 B at
// 15.77 / 16.50 / 18.04 / 23.23 cycles (4.06 / 15.51 / 31.94 / 46.84 B/clk; 576 B = IBW 269155's 18.0, 1088 B the
// channel). Linear between the small-read points; above 576 B the channel binds (CH_GBPS) and the floor stays at 18.04.
inline double door_read_floor(double nbytes) {
    if (nbytes <= 256.0) {
        return 15.77 + (16.50 - 15.77) * (std::max(nbytes, 64.0) - 64.0) / 192.0;
    }
    return nbytes <= 576.0 ? 16.50 + (18.04 - 16.50) * (nbytes - 256.0) / 320.0 : 18.04;
}
// PRV-10: a door's accept to response-head time, cycles: the unloaded single-reader round trip to the door less the
// same loop's round trip to a Tensix L1 page at the same hops (17), + the L1's own NOC_L1_READ 6 (ttsim-perf,
// Spec-level), less the DRAM response's streaming beyond its flits. Measured: exabox 285773, 64 / 576 / 1088 B:
// 143.6 / 141.7 / 147.6 (RT 416.3 / 425.2 / 443.2 vs L1 278.7 / 287.2 / 296.5 cycles); 29 hops: +99.5..111.9 DRAM,
// +110..112 L1 (9.2-9.3 per hop). Not read by the default price: the unloaded slot loop it fed, DOOR_RD x
// (DOOR_LAT + FL), is refuted by the same job (8 slots of 144 + FL cycles would cap a door at 18.3 cycles per 64 B
// read; measured 15.77)
inline constexpr double DOOR_LAT_CYC = 144.0;
// DOOR_RD: reads one DRAM door holds accepted, each held until its response's tail leaves the door's NIU. Measured:
// NTP 266622 (72 requests queue below row 7 = 8 door reads + 4 x 16 flits). DESIGN §2.30, §2.32 CMO round 4, §2.33.
inline constexpr int DOOR_RD = 8;
// RISC cycles to issue one read at the poll floor: one CMD_CTRL poll (a NoC register load of >= 7 cycles, ~6 stall)
// + 5 register writes + ~13 loop instructions; loops under ~24 instructions sit at 32. Measured: N1 disassembly
// (fp_model/n1/isa_loops) and zones. DESIGN §2.18 N1 "Issue cost per request", §2.25 ISR.
inline constexpr double C_ISS_FLOOR = 32.0;
// KRN (DESIGN.md 2.41): the posted output writes' fence (kernels/amm_ow_fence.h): after the writer's last posted page,
// one 64 B read per bank it wrote (nbanks, issued back to back at C_ISS_FLOOR each), then the read barrier: the last
// read's round trip. Derived from lat_read's pieces: FENCE_RT_HOPS = 17 + 12, a unicast and its reply cover each torus
// ring once when the core shares neither the door's row nor its column (the worst case over a core's 8 doors);
// T_SVC_DRAM_X the DRAM target; one 64 B data flit + header. Checked against the ORD probe's unloaded fence A (exabox
// 285654, one bank, core (1,2)): NoC0 433 / NoC1 554 measured vs lat_read at that placement + the posted flush 415 / 540.
inline constexpr int FENCE_RT_HOPS = 17 + 12;
inline double fence_cyc(int nbanks) {
    return double(nbanks) * C_ISS_FLOOR + 2.0 * (L_INJ + L_EJ) + double(L_HOP * FENCE_RT_HOPS) + T_SVC_L1 + T_SVC_DRAM_X +
           2.0;
}
// KRN7 (DESIGN.md 2.41 "fence-early, priced"): fence-early's early round (amm_ow_fence.h issue() before the writer's
// wait for its last subblock / tile: one 64 B read per bank written so far, then the wait for the command buffer to take
// the last read and the read VC's restore). Class K (our code's cost; DESIGN.md 2.48 FIT-1). FE_ROUND_CYC: one round of
// one read, STAMPED: device-profiler zone F_ISS less the zone's own 38 cycles: BANDS l70_wo in place, exabox 288194 /
// 288345, 152 / 150 -> 114 (QB2 p01t01 die 0, AICLK 1.35 GHz); 1D sub84_m32 prep's one-read round 116 (288412). Its
// part above one read (~80) is a once-per-program code path's cost on both RISCs and in finish() as well (flush-first's
// one read: 107): not the posted writes ahead (refuted by the same stamps: finish() reads after a satisfied flush and
// costs the same); the candidate is the cold instruction fetch (Blackhole: prefetcher off, cache invalidated at
// launch, 16 B lines at >= 8 cycles from L1), to be counted from the kernel's disassembly. FE_READ_CYC: each further
// read of a round. Derived: = C_ISS_FLOOR, the poll floor of a warm loop iteration (one CMD_CTRL poll + the register
// writes); the stamps give 85 + 29 per read over 1 / 2 / 4-read rounds (116 / 147 / 202, 288412). It replaces the 45
// read off one two-read early round against the BANDS round.
inline constexpr double FE_ROUND_CYC = 114.0, FE_READ_CYC = C_ISS_FLOOR;
// PIN-1 (DESIGN.md 2.48, §4 PIN-1): latencies and floors measured as times at AICLK F_MEAS_GHZ (1.35) whose mechanism
// runs on AICLK (NoC hops, L1, RISC loops, the dispatcher) except a DRAM access's GDDR side (its AXI interface and
// controller, on the DRAM clock; tt-isa-documentation "Clock domains"). at_clock_us: the AICLK part scaled to f, the
// fixed part (ns) kept: (us_meas - fixed) x F_MEAS / f + fixed; = us_meas at 1.35 GHz, so a price at 1.35 does not move.
// G_DOOR_NS: a DRAM access's fixed (GDDR-clock) part, held at its upper bound, the whole door latency DOOR_LAT_CYC at
// 1.35 GHz (106.7 ns), until PIN-2 measures it (the one-reader DRAM vs L1 round trip at two pinned clocks; needs the
// user's OK to force AICLK). The upper bound moves prices least at clocks below 1.35.
inline constexpr double F_MEAS_GHZ = 1.35;
inline constexpr double G_DOOR_NS = DOOR_LAT_CYC / F_MEAS_GHZ;
// Held (DESIGN.md 2.48 PIN-1): off by default (the measured time, as before) until PIN-2's pinned-clock measurement and
// the moved picks' device checks; debug hook PIN1=1 opts in (A / B only)
bool pin1_enabled();
inline double at_clock_us(double us_meas, double fixed_ns, double f) {
    return pin1_enabled() ? (us_meas - fixed_ns * 1e-3) * (F_MEAS_GHZ / f) + fixed_ns * 1e-3 : us_meas;
}
inline double fence_early_round_cyc(int nbanks) {
    return nbanks <= 0 ? 0.0 : FE_ROUND_CYC + double(nbanks - 1) * FE_READ_CYC;
}
// astream_out's row prologue per row and K block, cycles: 23 instructions incl. 6 chained loads + mul + mispredicted
// exit. Measured: MEAS_dm s18.1 (34 per row x block); N1 disassembly. DESIGN §2.18 N1.
inline constexpr double C_ROW = 34.0;
// Multicast packet terms (mc_packet), cycles. PR_HOP: path-reservation round trip per hop (Measured: NOC-19, one
// destination 1-9 hops, rms 0.8; ISA bound 2 x 9 = 18). PKT_GAP: NIU per-packet gap beyond the flits (Measured: NOC-22,
// posted no-PR 268 = 257 + 11). PR_FIX: the rest of a reserved packet (Derived: NOC-19's 270 - 257 - 11). ACK: one ack
// flit per destination per non-posted packet (Measured: NOC-21 slope 0.9; ISA Counters.md: one flit). DESIGN §2.18 N1
// "Multicast".
inline constexpr double PR_HOP = 16.06, PKT_GAP = 11.0, PR_FIX = 2.0, ACK = 0.9;
// Atomics, cycles. ATOM_TGT: increments to one L1 word serialize at the target (Measured: MEAS_dm s17.5 w9_cred, last
// credit 850 + 10.3 N). C_ATOM_ISS: RISC issue of one atomic, 1 poll + 7 register writes (Measured: N1 disassembly).
// SMALL_PKT: a 1-4 KB non-posted packet to one destination, issue + ack round trip floor (Measured: NOC-29).
// DESIGN §2.18 N1 (credit_chain), N14.
inline constexpr double ATOM_TGT = 10.3, C_ATOM_ISS = 25.0, SMALL_PKT = 104.0;
// N_VC_RESP / N_VC_REQ: VC numbers per class (2 dateline x 2 buddy). Spec: ISA NoC/README.md VC number,
// RoutingPaths.md "Congestion". K_RESP: a DRAM door streams one response at a time (Measured: N1 probe P3, reader B
// dragged to A's pace, run2_p01t01). DOOR_KRESP: K_RESP counted per door (bank, NoC), not per channel (Measured: N2
// whole-program Sim of k16k vs W8). DESIGN §2.18 N1 "A DRAM door streams one response at a time", N2.
inline constexpr int N_VC_RESP = 4, N_VC_REQ = 4, K_RESP = 1, DOOR_KRESP = 1;
// Requests a DRAM door holds accepted before the rest queue in its input FIFOs (hol_waits). Measured: N9
// probe P13 (exabox 234433, p01t01): a crossing reader waits (4 d - 6.5) door pieces at depth d. DESIGN §2.18 N9 / N10.
inline constexpr double REQ_DOOR_ACC = 6.5;
// N_REQ_VC: unicast request VC numbers a kernel can pin (classes 0b00 / 0b01 x buddy; Spec: ISA NoC/README.md).
// REQ_VC_BUF: request buffer per (link, VC, dateline) in requests (Measured: N10 probe P16, exabox 234689, plateau 16
// requests x 348 cycles; ttsim 16 flits per VC). DESIGN §2.18 N10, §2.25 ISR-6.
inline constexpr int N_REQ_VC = 4, REQ_VC_BUF = 16;
// ISR-6: ttsim-private noc_perf.h (BH router, fitted to the RTL): a link with NOC_LOW credits in use sends on a VC only
// once all of its credits are back; a credit is back NOC_CREDIT cycles after its flit left the next router
// (Spec: ttsim-private src/noc_perf.h NOC_LOW_THROUGHPUT / NOC_CREDIT, as ttsim models the RTL; NOC_LOW = 3 x
// REQ_VC_BUF agrees with P13's plateau of 48. DESIGN §2.25 ISR-6.)
inline constexpr int NOC_LOW = 48, NOC_CREDIT = 7;
// ETH_Y: Ethernet cores sit on physical row 1 (SoC descriptor). ETH_PKT_FLITS: one 4 KB fabric packet on the NoC =
// 64 data flits + header (Derived: 4096 / FLIT + 1). DESIGN §2.17.X3 (N7 fabric streams).
inline constexpr int ETH_Y = 1, ETH_PKT_FLITS = 65;
// DRAM doors (physical NoC coordinates) per bank 0-7: NoC0 = the firmware's tile, NoC1 = tt-metal's tile 1.
// Spec: CAT DRM-15 and the BH SoC descriptor. DESIGN §1.1 (D1-D4).
inline constexpr std::array<XY, 8> EP_NOC0{{{0, 11}, {0, 2}, {0, 9}, {0, 5}, {9, 11}, {9, 3}, {9, 8}, {9, 6}}};
inline constexpr std::array<XY, 8> EP_NOC1{{{0, 1}, {0, 10}, {0, 4}, {0, 7}, {9, 1}, {9, 10}, {9, 4}, {9, 7}}};
// Physical Tensix columns before harvesting (x 0, 8 and 9 hold no Tensix). Spec: ISA Coordinates.md.
// DESIGN §1.9, §2.26 HRV (the die's true columns come from ENABLED_TENSIX_COL, not this list).
inline constexpr std::array<int, 14> PHYS_TENSIX_COLS{1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
// Physical x of Ethernet channel c (SoC descriptor's eth order). DESIGN §2.17.X3.
inline constexpr std::array<int, 14> ETH_X{1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10};
// RISC issue cycles per request of each kernel's compiled loop (noc.cpp: the table and its sources). DESIGN §2.18 N1.
double c_iss(const std::string& kernel);  // C_ISS[...]

// A link: router hop (noc, a -> b), injection ('i', noc, a), ejection ('e', noc, a), or a pseudo-link such as a DRAM
// channel ('ch', bank).
struct Link {
    enum Kind : int8_t { Hop = 0, Inject = 1, Eject = 2, Channel = 3 };
    Kind kind = Hop;
    int8_t noc = 0;
    XY a{0, 0}, b{0, 0};
    int v = 0;  // Channel: the bank
    auto operator<=>(const Link&) const = default;
    static Link hop(int noc, XY a, XY b) { return {Hop, int8_t(noc), a, b, 0}; }
    static Link inj(int noc, XY a) { return {Inject, int8_t(noc), a, {0, 0}, 0}; }
    static Link ej(int noc, XY a) { return {Eject, int8_t(noc), a, {0, 0}, 0}; }
    static Link ch(int bank) { return {Channel, 0, {0, 0}, {0, 0}, bank}; }
};
using Route = std::vector<Link>;

// link capacities: `dflt` unless listed (_noc._Caps / a float cap)
struct Caps {
    double dflt = LINK_B;
    std::map<Link, double> special;
    double at(const Link& l) const {
        auto it = special.find(l);
        return it != special.end() ? it->second : dflt;
    }
};

// The GDDR channel's rate in bytes per AICLK cycle at AICLK f GHz: CH_GBPS / f (the channel has its own clock, so its
// B/clk figure moves with AICLK). DESIGN §1.4, §2.39 P8.
double ch_bclk(double f_ghz);

// physical positions of the logical worker grid (harvest): logical column i -> physical NoC0 column phys_x[i]; rows
// are not harvested (logical y -> physical y + 2). Without phys_x the columns follow the east-anchor rule (anchor 6:
// columns 7, 14, 16 missing; anchor 7: 14, 15, 16), the pre-HRV inference. DESIGN §1.9, §2.26 HRV.
struct Die {
    std::vector<int> phys_x;
    int gx = 11, gy = 10;
    explicit Die(std::optional<std::vector<int>> phys_x = std::nullopt, int east_anchor = 7, int gx = 11, int gy = 10);
    XY phys(int x, int y) const { return {phys_x[x], y + 2}; }
};

// Router hops and links of a unicast: dimension order on the torus, NoC0 east then south, NoC1 north then west.
// Spec: ISA RoutingPaths.md. DESIGN §1.3.
int hops(int noc, XY src, XY dst);
Route route(int noc, XY src, XY dst);

// Request head-of-line blocking (N9 / N10, DESIGN §2.18). req_dateline: the dateline bit per link (set on a
// dimension's wrap link, cleared on the turn); requests on one static VC with different dateline bits use different
// VC numbers (Spec: ISA NoC/README.md; Measured: N10 P15, exabox 234689, replay RMS 2.66 k vs 4.97 k cycles without).
std::vector<int> req_dateline(int noc, const Route& rt);
// {(i, door)} sorted
std::vector<std::pair<int, XY>> req_crossings(int noc, const std::vector<std::pair<XY, XY>>& flows);
// door -> vc, doors sorted: the request VC per door that leaves the fewest crossing requests sharing a VC with the
// door they cross (exact branch and bound over <= 8 doors). A placement choice priced by the model, not a cost.
std::map<XY, int> assign_vcs(int noc, const std::vector<std::pair<XY, XY>>& flows, int nvc = N_REQ_VC);
// flow index -> cycles (only flows that wait): flow i waits, at each door d2 its requests cross on its own VC and link,
// behind d2's flows' outstanding requests beyond their share of `acc` (REQ_DOOR_ACC) x d2's piece time; waits add over
// the doors passed (one FIFO per (link, VC, dateline), so they serialize). merge (N10): requests issued together at a
// block barrier interleave round robin, so at most outstanding[i] are ahead. Measured: N9 P13, N10 P16 / hol1d.
// DESIGN §2.18 N9 / N10.
std::map<int, double> hol_waits(
    int noc,
    const std::vector<std::pair<XY, XY>>& flows,
    const std::vector<int>& vcs,
    const std::vector<double>& outstanding,
    const std::map<XY, double>& piece_cyc,
    double acc = REQ_DOOR_ACC,
    bool mutual = false,
    bool merge = false);
// Request-tree round-robin shares of one door's backlogged reader flows (N11 / N12): at every router on the way to the
// door the active inputs (entry link + dateline bit, or local injection) take equal turns, recursively up the tree, so
// a flow that merges last gets the smallest share (the saturated parking lot). Mechanism: router input-port round robin
// (Measured: W9 BANK_PORT_RR, MEAS_dm s17.3). Used by cost1d (readahead_steal, the il read). DESIGN §2.18 N11 / N12;
// §2.33 round 18 (it orders the il readers' lags only partly: Spearman 0.66-0.70).
std::vector<double> rr_shares(int noc, const std::vector<XY>& srcs, XY door);


// The input of dst's router a request arrives on: NoC0 travels x first, so only dst's own row arrives on the row
// input; NoC1 travels y first, so only dst's own column arrives on the column input (MEAS_dm s17.3). DESIGN §2.18.
std::string in_port(int noc, XY src, XY dst);
// Multicast geometry (rect = x0, y0, x1, y1 physical, inclusive). mc_hops: the hops the path reservation pays =
// sender -> start corner + the rectangle's span, less one per dimension when the sender sits inside it (the tree closes
// on its own router). Measured: N1 probe P6, wrong corner 1x2 / 2x1 / 2x2 / 4x4 / 7x10 = 11 / 16 / 27 / 27 / 27 hops,
// within 1 %. mc_tree: the links a packet occupies (route to the corner, the start row, each column, every eject).
// DESIGN §2.18 N1 "Multicast".
int rect_span(const std::array<int, 4>& rect);
XY mc_start(int noc, const std::array<int, 4>& rect);
int mc_hops(int noc, XY src, const std::array<int, 4>& rect);
Route mc_tree(int noc, XY src, const std::array<int, 4>& rect, const std::vector<XY>& dests);

// Flits on the wire: one header per <= PKT_MAX packet + ceil(bytes / 64) data flits. Spec: ISA NoC/README.md.
int64_t flits(double nbytes);
// a door column's request FIFO head-of-line: the fraction of the door rate each of k busy doors delivers (k <= 4: a
// column has four doors). The column's doors take reads from one request FIFO in order, each only while it holds
// < DOOR_RD accepted reads; the readers' door order is random (uniform over the k busy doors: a modelling choice),
// each door serves one read per slot. Derived (PLN, DESIGN §2.50): the exact stationary value of that slotted chain
// (states: the doors' outstanding counts when the FIFO head blocks; per slot every busy door serves one, the blocked
// read joins its door, further reads join while their door has room; the fraction = E[busy doors] / k): k = 2
// (2 cap + 1) / (2 cap + 2) = 17 / 18, k = 3 1029108784107784169 / 1125253248977475313, k = 4 0.894347065741728 (a
// 91-digit rational), solved exactly over the 9 / 45 / 165 reachable states. It replaces the 20 000-read LCG run of the
// same chain (0.945 / 0.913 / 0.900, sampling noise up to 0.006). Measured NTP 266622 round 5: 0.976 / 0.94 /
// 0.86-0.87 at 2-4 doors. DESIGN §2.33 round 6, §2.32 CMO round 4.
double door_hol_frac(int k);
// AICLK cycles one door spends on one read of nbytes with k doors of its column busy: the max of three resources, any
// of which can bind: the channel's bytes behind the column FIFO (nbytes / (ch_bclk(f) x door_hol_frac(k))), the
// per-request floor T_REQ_MIN, and the response's flits on the door's one link. Gives 576 / 1088 / 2048 B one door
// alone 32.0 / 47.06 / 47.06 B/clk at 1.345 GHz (measured 32.0 / 46.9 / 47.4). DESIGN §2.32 CMO round 4.
double door_read_cycles(double nbytes, double f_ghz, int k = 1);
// First flit NIU to NIU over h hops: L_INJ + L_HOP h + L_EJ (the pieces in series). DESIGN §2.18 N1 "Latency".
double lat_oneway(double h);
// A lone read, issue to data in L1: c_iss + 2 x (L_INJ + L_EJ) + L_HOP x (request + response hops) + T_SVC (+ DRAM) +
// flits (in series: nothing overlaps for a lone read). Measured: MEAS_dm s10.6 within 1.3 %. DESIGN §2.18 N1.
double lat_read(int noc, XY reader, XY target, double nbytes = 2048, bool dram = false, double c_iss = C_ISS_FLOOR);
// One multicast packet back to back as its sender sees it: flits + PKT_GAP + (PR_FIX + PR_HOP H if it reserves the
// path) or + ACK D if non-posted (Measured: NOC-19 / 21 / 22). A linked run reserves only on its first packet (Spec:
// ISA MemoryMap.md NOC_CMD_VC_LINKED); unlinked (tt-metal's default) reserves on every packet. DESIGN §2.18 N1.
double mc_packet(double nbytes = PKT_MAX, double H = 0, double D = 1, bool reserve = true, bool posted = false);
double mc_linked_run(double nbytes, double H, double D, bool posted = false);
double mc_unlinked(double nbytes, double H, double D);
// Valid word -> members -> nrecv atomic increments into the owner's semaphore: one-way trip + member reaction (react
// 49 cycles: go -> atomic issue, Measured: N1 probe P4) + C_ATOM_ISS + one-way trip + nrecv x ATOM_TGT (serialized at
// the target). Open: -14 % at nrecv 31. DESIGN §2.18 N1, N14; CONSTANTS_REGISTER §8.
double credit_chain(double nrecv, double h_valid = 0, double react = 49.0);

// flows: (links, rate cap / demand) in the caller's order; results in that order
using Flows = std::vector<std::pair<Route, double>>;
// Max-min fair rates by progressive filling: all unfrozen flows rise together; the flows of the first link that fills
// (or a flow at its cap) freeze. Mechanism: flit interleave between VCs on a shared link (Spec: ISA RoutingPaths.md
// "Congestion"); Measured: per-flow max-min and input-port round robin agree within 3 % on every recorded case.
// DESIGN §2.18 N1 "Router arbitration".
std::vector<double> maxmin(const Flows& flows, const Caps& cap = {});
// water-fill cap over demands (in the caller's order) -> shares in that order
std::vector<double> fill(double cap, const std::vector<double>& demands);
// PSF step 3 (DESIGN.md 2.36): max-min rates by progressive filling, exactly: every unfrozen flow's rate rises
// together; a link that fills freezes its unfrozen flows, a flow also freezes at its demand. At most one step per
// link. At a link that fills, every port is within its port-fair share of the rates it then carries (the ports'
// totals sum to the capacity), so the port-fair rule freezes the same flows; portfair's damped iteration instead
// settled on one point of a continuum of port-fair fixed points (DESIGN.md 2.36; removed by PLN, §2.47).
std::vector<double> maxmin_fill(const Flows& flows, const Caps& cap = {});
// PSF step 3 (rule R, DESIGN.md 2.36 / 2.33): the measured merge rule. Every router output serves its active input
// ports by flit-level round robin: a link's capacity is water-filled over its input ports (a port gets at most what
// arrives on it, what it cannot use goes to the others), and a port's grant is split over its flows in proportion to
// the rates they arrive with (a port's flows keep their upstream shares downstream). Walked link by link along the
// routes from the flows' demands; on a torus a link can sit downstream of itself through other flows, so the walk
// repeats until no rate changes (rates only fall: it settles). -> each flow's rate out of its last link
std::vector<double> rule_r(const Flows& flows, const Caps& cap = {});
// P8: rule_r's structure (links in first-seen order, their input ports, each port's (flow, hop) pairs) built once for a
// set of flows, run for any caps with the same operations in the same order (rule_r = rule_prep + rule_run)
struct RulePrep {
    std::vector<Link> links;
    std::vector<uint32_t> lport;    // per link: its first port (links + 1 entries)
    std::vector<uint32_t> pfh;      // per port: its first (flow, hop) entry (ports + 1 entries)
    std::vector<int32_t> fh_f, fh_h;
    std::vector<uint32_t> off;      // per flow: its first out slot (flows + 1 entries)
    std::vector<double> dem;        // per flow: its demand
};
RulePrep rule_prep(const Flows& flows);
std::vector<double> rule_run(const RulePrep& p, const Caps& cap = {});
// The share one flow asking for everything gets when it water-fills cap with flows asking others_sorted.
double level(double cap, const std::vector<double>& others_sorted);

// DOOR1 (DESIGN.md 2.84): the coupled per-reader DRAM door service, one formulation for every reader set (2D in0
// senders, BANDS / GATHER weight readers, the 1D il read, sparse readers). Reader i reads the fraction frac[i][d] of its
// pages from door d (EP_NOC0 / EP_NOC1 by `noc`), in issue order, keeps win[i] pages in flight (its issue window, e.g.
// block pages x blocks ahead; empty or +inf: backlogged) with the unloaded round trip rt[i] (cycles; the farthest of
// its doors), and runs at most at own[i] (+inf allowed). Its pace = min(own_i, win_i / (rt_i + wait_i)). Stage 1: door
// prices (every door a FIFO; the door with the highest clearing wait binds all its readers; doors fixed in descending
// price, <= 8 rounds, one monotone root find each). Stage 2: at each binding door the queue beyond DOOR_RD - 1 spills
// into its request tree (router input ports, then VC buffers of REQ_VC_BUF, by round robin; readers in one buffer share
// its wait), solved top-down once per door with the readers it binds closed (capped at the room their other doors
// leave) and the others open. Every-bank readers stay near fair (spread from rt), one-door readers get the tree's
// shares flattened by their windows. Exact, finite, deterministic. Units: own, door_cap and the paces in pages per
// cycle (any per-cycle unit, the same for all), win in pages, rt in cycles. DOOR3: resp_bytes > 0 (the bytes of one
// read) adds the response network: every link of the responses' routes that can bind is a stage-1 resource of
// LINK_B / (flits x 64) pages a cycle (DESIGN.md 2.84 DOOR3); 0 = without it (bit-identical to DOOR1).
// DOOR4: phase (n x 8, optional): phase[i][d] = the phase (0, 1, ...) in which reader i reads door d, the doors of
// one phase read at once (its in-flight blocks' banks), the phases one after the other (e.g. 2-page in0 blocks 2
// ahead: doors 0-3 then 4-7). A reader with >= 2 phases and a finite window then takes each door tree's wait, time-
// additive over its phases (DESIGN.md 2.84 DOOR4). Empty or one phase: DOOR3's result, bit-identical.
struct Coupled {
    std::vector<double> pace;    // per reader, over all its doors
    std::vector<double> served;  // per door
};
Coupled coupled_pace(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const std::vector<double>& door_cap,
    const std::vector<double>& win = {},
    const std::vector<double>& rt = {},
    double resp_bytes = 0.0,
    const std::vector<std::vector<int>>& phase = {});

// DOOR1: finite work[i] pages per reader, drained in phases at reader completions with coupled_pace among the active
// readers (<= N phases). A block-0 burst = win +inf, work = the block. resp_bytes as coupled_pace. -> finish times (cycles).
std::vector<double> coupled_drain(
    int noc,
    const std::vector<XY>& readers,
    const std::vector<std::vector<double>>& frac,
    const std::vector<double>& own,
    const std::vector<double>& door_cap,
    const std::vector<double>& work,
    const std::vector<double>& win = {},
    const std::vector<double>& rt = {},
    double resp_bytes = 0.0,
    const std::vector<std::vector<int>>& phase = {});

// Fabric streams (N7, DESIGN §2.17.X3: the per-die "Ethernet cap" is NoC links): each stream a flow worker -> its
// Ethernet core, max-min on 64 B/clk links, no faster than its RISC loop (loop_us). -> us per packet. Open: the shared
// links deliver only 0.66-0.68 of their max-min share at 1.35 GHz (missing mechanism, not priced).
XY eth_core(int ch);
struct EthStream {
    XY worker;
    int ch = 0, noc = 0;
    double loop_us = 0;
};
// GCL3: pkt_flits = one packet's flits on the worker -> Ethernet-core route (ETH_PKT_FLITS: 4 KB + the header)
std::vector<double> eth_stream_times(const std::vector<EthStream>& streams, double f_ghz = 1.35, double pkt_bytes = 4096,
                                     int pkt_flits = ETH_PKT_FLITS);

}  // namespace ttnn::experimental::prim::automatmul::noc
