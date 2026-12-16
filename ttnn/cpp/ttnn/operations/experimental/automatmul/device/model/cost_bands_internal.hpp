// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// cost_bands.cpp's helpers that cost_bands_sim.cpp uses (not part of the model's API).
//
// The BANDS / ROWS constant pool (namespace C) and the helpers cost_bands_sim.cpp and cost_rows.cpp share. Each
// constant carries its mechanism, its source and its DESIGN section. Source tags: Spec (a hardware document or the
// kernel / firmware source), Measured (a direct probe or in-situ zone measurement), Derived (from other constants),
// FITTED (a value fitted to measurements, or a factor that stands for an unpriced mechanism), PROVENANCE UNKNOWN. Most
// values were taken from the Python model's Consts (_cost_bands.py, last tree 862a97114db, DESIGN §0), whose inline
// tags are summarised here; the 2026-11-24 register of the older ones is qwen38-mm-bw/fp_model/CONSTANTS_REGISTER.md
// §3b. Units: AICLK cycles (CYC / _CYC / C_*), microseconds (_US), GB/s, B per AICLK cycle (B_PER_CLK). MEAS_dm /
// MEAS_cp sections are cited as "MEAS_dm s4"; CATALOG ids (perf-data/CATALOG.md) as "NOC-19".

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

// _cost_bands.Consts at their defaults (source tags in _cost_bands.py)
// Constants not read by any C++ code here (kept as the Python's pool): L_DRAM_US (replaced by WLAT_NOC, lower_bound
// uses the literal 1.3 only without readers), WR_DOOR_CYC (the write door is noc::wr_door_cyc), BW_W_DRAM.
namespace C {
// AICLK cap, GHz: the TDP clock solve starts here and lower_bound prices at it. Spec: firmware AICLK_LIMIT_MAX 1350 MHz
// (CATALOG CLK-1). DESIGN §1.8.
inline constexpr double F_MAX = 1.35;
// GDDR6 channel rate for NoC0 weight readers, GB/s per channel: 8 x 63.4 = 507 GB/s with 4 readers per channel and 16
// KB requests. Measured: CATALOG DRM-2/3 (GB/s computed from cycles at 1.35 GHz). Capped at EP_B_PER_CLK x f in
// channel_rates. DESIGN §1.4, §2.3.
inline constexpr double CH_GBPS = 63.4;
// Channel rate for endpoint-row weight readers on NoC1, GB/s per channel. Measured: CATALOG DRM-7 (one run, 6 channels,
// 350.7 GB/s). DESIGN §2.3 (NoC assignment).
inline constexpr double CH_GBPS_NOC1 = 58.5;
// NoC link and DRAM endpoint port rate: one 64 B flit per AICLK cycle per link per direction. Spec: BH NoC README
// NOC_BYTES_PER_CYCLE (CATALOG NOC-1); DRM-11's x0.92 removed (DESIGN §2.0). Every link-bound term here divides by it.
inline constexpr double EP_B_PER_CLK = 64.0;
// Not read (WLAT_NOC computes the first response, DESIGN §2.18 N2). Was the saturated-stream first response, CATALOG
// DRM-13 (derived from profiler zones, no isolated latency probe).
inline constexpr double L_DRAM_US = 1.3;
// First response of an L1 activation page, and the barrier after L1 output writes, us. Measured: MEAS_dm s4 0.21-0.27
// us (s10.6 lone L1 read 230-390 cycles). Note: a fixed time, not cycles, so it does not scale with the clock.
inline constexpr double L_L1_US = 0.25;
// First response of a 2 KB DRAM activation page under the weight load, us. Measured: MEAS_dm s4 (0.43 idle, 0.47-0.55
// loaded). Only the initial value of Sim::lat for DRAM input: PAGE_NOC (page_terms, DESIGN §2.18 N3) replaces it on
// every DRAM-input path.
inline constexpr double L_PAGE_DRAM_US = 0.5;
// per call (BSM): a traced call's period = the launch gap + the kernel span
// BSM (DESIGN §2.18 BSM, 2026-11-26): stamped on 22 BANDS programs (p11t03 die 0, tt-metal main 21a3626), each core's
// own clock frame (per-tile wall clocks are offset up to ~650 cycles).
// Measured: 0.67-0.68 us at 1.35 GHz = 911 cycles inside a trace, flat over 20-110 cores (fp_model/bsm/own.py).
// DESIGN §2.3 (Cost model), §2.18 BSM.
inline constexpr double T_LAUNCH_CYC = 911.0;   // last core's end -> next program's kernels start
// Measured: wstream's first block's requests issued 344-376 cycles after kernel start (one-piece blocks, 20 programs),
// less that piece's issue (~30) = 330; the simulated timeline starts at the first request. DESIGN §2.18 BSM.
inline constexpr double T_PRE_W_CYC = 330.0;    // wstream kernel start -> its first request
// FITTED (inherited): the old BANDS fixed term T_GAP 1.25 us (MEAS_dm s6, per-core runtime args before the argument
// tables) + T_START 0.2 us (a residual over 108 decode points, CONSTANTS_REGISTER: [I] NM). Kept for ROWS because no
// ROWS program was stamped and ROWS' span model is under where it is picked (BSM). DESIGN §2.3 (Cost model), §2.18 BSM.
inline constexpr double ROWS_FIXED_US = 1.45;   // ROWS: the old T_GAP + T_START, kept (no ROWS program stamped)
// Measured: per call above the own span 0.84-0.95 us (median 0.91) = 0.675 + 2.35 / 10 in the 10-call protocol. Not in
// the price (common to every mode, DESIGN §4 N14-5); launch_floor takes its tenth out because DISP_E0 includes it.
// DESIGN §2.18 BSM.
inline constexpr double REPLAY_US = 2.35;       // per execute_trace replay beyond the launch gap (not in the price)
// launch_floor = DISP_E0 + DISP_E1 n + ncb (DISP_CB0 + DISP_CB1 n) - REPLAY_US / 10, us (n cores, ncb CBs): a program's
// traced period never goes below an empty program's, because the dispatcher writes the next launch while this one runs.
// FITTED: an affine law through the measured empty-program periods (3 kernels, argument tables, no CB: 1.076 / 1.040 /
// 1.175 us on 1 / 32 / 110 cores; +0.069 / +0.099 / +0.134 us per CB; fp_model/bsm/hw/empty_pt.py, p11t03 d0). DESIGN
// §2.18 BSM.
inline constexpr double DISP_E0 = 1.06;         // empty program's traced period (launch_floor) ...
inline constexpr double DISP_E1 = 0.00055;      //   + per core
inline constexpr double DISP_CB0 = 0.069;       //   + per CB
inline constexpr double DISP_CB1 = 0.00059;     //   + per CB and core
// Not read: the BANDS write phase calls noc::wr_door_cyc (N14's 45.8 per 2 KB scaled by the page bytes by default; the
// held PWR probe form WR_DOOR_PKT + WR_DOOR_FLIT x flits with debug hook WRDOOR=1, DESIGN §2.33 round 16). Measured: a
// DRAM door ingests one 2 KB write per 45.8 AICLK cycles (CLK W1, one door alone, p03t08 / p01t01 / p04t03; DESIGN
// §2.18 CLK, N14).
inline constexpr double WR_DOOR_CYC = 45.8;    // BSM2: a DRAM door passes one 2 KB write per 45.8 AICLK (CLK W1)
// Switch (BSM, G4): a forward round's partners get the chunk only once it has crossed its busiest NoC0 link, shared
// with the rounds of other readers that overlap it in time. Sim::closed takes the overlap as a fixed point of the
// rounds' intervals (DESIGN §2.38 step 2); the per-block simulation reads the previous clock iteration's rounds. DESIGN
// §2.18 BSM.
inline constexpr bool FWD_OVERLAP = true;       // BSM (G4): forward rounds share their busiest NoC0 link
// Activation page landing interval per sender, cycles per 2 KB page, with 1 and with 8 concurrent senders, interpolated
// linearly in between (an assumption) under the weight stream. Measured: MEAS_dm s4 16-page barrier loop (dm_read lab
// kernel, 70-cycle issue loop). DRAM: computed into Sim::cpage but not used on any DRAM-input path (PAGE_NOC prices the
// pages, DESIGN §2.18 N3).
inline constexpr double C_PAGE_DRAM = 78.5;
inline constexpr double C_PAGE_DRAM_8 = 88.0;
// L1 input's page landing interval: 77 (1 sender) to 73 (8 senders). FITTED: DESIGN §2.18 R1 calls it the fitted
// landing that covers the barrier window; MEAS_dm s10D measured 34 per page for the issue alone (CONSTANTS_REGISTER:
// refuted as an issue rate). Used for L1 input in ring_issue, the closed chunk line and lower_bound.
inline constexpr double C_PAGE_L1 = 77.0;
inline constexpr double C_PAGE_L1_8 = 73.0;
// Output write issue on the RISC: first page 66, each further page 48 cycles (47-50). Measured: MEAS_dm s1. A member's
// writes end no earlier than its own issue (Sim::run tails).
inline constexpr double C_WPAGE0 = 66.0;
inline constexpr double C_WPAGE = 48.0;
// Not read by BANDS since BSM2 (the write phase is the busiest link / door of the writes' routes). Was the aggregate
// DRAM write cap, MEAS_dm s1 236-243 B/clk.
inline constexpr double BW_W_DRAM = 236.0;
// Aggregate L1-interleaved output write rate, B per AICLK cycle over the whole die (an aggregate cap, not one link).
// Measured: MEAS_dm s1 680-722 B/clk. Used only for an L1-interleaved output (not sharded).
inline constexpr double BW_W_L1 = 700.0;
// Hops charged to a multicast from the corner opposite its NoC's start corner (its path reservation wraps the torus):
// 705-714 cycles per 16 KB = 270 + 16.06 x 27. Measured: MEAS_dm s3 (every wrong-corner rectangle measured H = 27).
// Used in cost_bands.cpp mc_hops. DESIGN §1.3, §2.3.
inline constexpr double MC_WRONG_H = 27.0;
// A multicast is 19-24 % slower while DRAM traffic on the other NoC lands in its receivers (MEAS_dm s4; 20-30 % s10.8).
// FITTED: DESIGN §2.0 lists it as fitted residue (the receiver law is unpriced, §2.18 N6-N8). In the simulation it
// cancels (ring: divided out then multiplied back; resident: RES_LINKED uses 1), so multicasts are priced bare, as
// measured in situ (MEAS_dm s18.4, DESIGN §2.18 R1). lower_bound no longer applies it (PRV-1, DESIGN §2.40: a bound
// term above the estimate's); still applied in ROWS' wdist_cycles (L1 input).
inline constexpr double MC_RECV_SLOW = 1.2;
// Linked multicast: 16 KB = 256 flit cycles + MC_LINK_FIX + MC_LINK_DEST x D (D destinations: the acks) per packet;
// only the run's first packet reserves the path. Measured: CATALOG NOC-21 (267 + 0.9 D), confirmed MEAS_dm s10.5.
// DESIGN §2.18 (Multicast).
inline constexpr double MC_LINK_FIX = 11.0;
inline constexpr double MC_LINK_DEST = 0.9;
// Compute slowdown per K block from NoC writes landing in the computing core's L1, cycles. Measured: MEAS_cp s4 probe
// 90-110 (unpaced 16 KB writes at 44-53 B/clk). In situ BSM measured 0-66 cycles per block beyond the pair cycles where
// compute binds; 44 everywhere made ab_check worse, so 100 is kept (DESIGN §2.18 BSM, §4 BSM-5).
inline constexpr double C_BLK_NOC = 100.0;
// Channel occupancy per request beyond its bytes, cycles: writes (wr_delay) and NoC1 weight reads. FITTED: the
// intercept of MEAS_dm s2 run A's placement-blind affine fit (4-10 cycles; link sharing sits in the intercept). DESIGN
// §1.4, §2.25.
inline constexpr double REQ_A_CYC = 5.0;  // writes (out_tail); weight reads use REQ_A_RD (ISR)
inline constexpr double REQ_A_RD = 0.5;  // NoC0 weight read occupancy; Measured MEAS_dm s10.6, DESIGN §2.25
// Channel bytes per cycle of a request's data (occupancy = REQ_A + bytes / REQ_B). Measured: MEAS_dm s2, s10.6 (46.9
// B/clk). Sets the request-size efficiency in channel_rates.
inline constexpr double REQ_B = 47.0;
// wstream's issue loop, RISC cycles per request; a reader's rate cap is piece / loop cycles x f (DESIGN §2.25, replaces
// RD_REQ_CYC 50). C_ISS_ROW: the division-free row-strided loop, 14 instructions with the CMD_CTRL and outstanding-read
// polls = the poll floor (Spec: disassembly isr/ws_new.dis). C_ISS_PIECE: the generic piece loop's 6-7 divu / remu per
// piece; Measured in situ 175-262 cycles per request on the pre-ISR kernel (235-247 typical).
inline constexpr double C_ISS_ROW = 32.0;     // ISR: wstream's division-free row loop (poll floor, disassembly)
inline constexpr double C_ISS_PIECE = 238.0;  // ISR: wstream's generic piece loop (6-7 divu / remu per piece) [M]
inline constexpr double T_RESP_MIN = 32.0;  // door floor per response; Measured (ISR probes), DESIGN §2.25
// Multicast / unicast packet costs, cycles: MC_FIX beyond the flits of a path-reserving packet (270 = 256 + 14), MC_HOP
// per hop of the reservation round trip, UC_FIX beyond the flits of a 16 KB unicast (268 = 256 + 12). Measured: CATALOG
// NOC-19 (270 + 16.06 H), NOC-21 / NOC-22. DESIGN §1.3, §2.18 (Multicast).
inline constexpr double MC_FIX = 14.0;
inline constexpr double MC_HOP = 16.06;
inline constexpr int PKT = 16384;  // NOC_MAX_BURST_SIZE, bytes per NoC packet. Spec: tt-metal (CATALOG NOC-18)
inline constexpr double UC_FIX = 12.0;
// The bare linked multicast run, cycles: nbytes to D destinations over a path reservation of H hops = the flits
// (bytes / 64) + MC_FIX + MC_HOP H (the first packet reserves the path) + MC_LINK_FIX + MC_LINK_DEST D per further
// packet + the valid word as one more linked flit (1 + MC_LINK_FIX + MC_LINK_DEST D). Derived from NOC-19 / NOC-21.
// Sim::mc_send and Sim::mc_cost charge it x kf x k_same (mc_sets' conflict factor and MC_SAME_RECT_K, each >= 1);
// lower_bound charges it bare, so the bound's multicast term never exceeds the estimate's (DESIGN §2.40 PRV-1).
inline double mc_linked_cyc(int64_t nbytes, double H, double D) {
    const int64_t npk = std::max<int64_t>(1, (nbytes + PKT - 1) / PKT);
    return double(nbytes) / 64.0 + MC_FIX + MC_HOP * H + double(npk - 1) * (MC_LINK_FIX + MC_LINK_DEST * D) + 1 +
           MC_LINK_FIX + MC_LINK_DEST * D;
}
// A forwarding reader's 16 KB read with one request in flight (P = 4 read phase, its bank busy with the others'
// writes): its next chunk arrives no earlier than its forward's end + this per 16 KB (FWD_SERIAL). Measured in situ:
// MEAS_dm s9B / s10.11 (a composite of hops, channel and one-in-flight latency). DESIGN §2.3 (Forwarding costs).
inline constexpr double C_RD1_16K = 811.0;
// Weight forwarding at P >= 2: ~370 cycles per partner per 16 KB, serial with the reader's read issue on its RISC (44
// B/clk per destination vs 268 for the bytes / 64 + 12). Measured: MEAS_dm s9B. With C_RD1_16K it reproduces s9B P =
// 1-4 (1394 / 1394 / 1551 / 1921 vs 1387 / 1390 / 1534 / 2086). DESIGN §2.3.
inline constexpr double FWD_CYC_16K = 370.0;
// K-split partial unicast to band 0 while idle: XCH_FIX + XCH_PER_2K per 2 KB (33 per 2 KB = 62 B/clk, about the link).
// Measured: MEAS_dm s9C. XCH_SEM: the trailing semaphore write; s9C did not include it and estimated ~200-240, so 220
// is an estimate, not a measurement. Used by xch_cycles (cost_bands.cpp). DESIGN §2.18 N2 (XCH_LOAD_T).
inline constexpr double XCH_FIX = 205.0;
inline constexpr double XCH_PER_2K = 33.0;
inline constexpr double XCH_SEM = 220.0;
// FITTED (DESIGN §2.0 fitted residue): stacked 'split' senders whose routes cross: 3420 vs 2929 cycles per 64 KB chunk
// alone (MEAS_dm s10.5, linked). Used in cost_bands.cpp mc_sets.
inline constexpr double MC_RR_SPLIT_K = 1.17;
// FITTED (DESIGN §2.0 fitted residue): two conflicting far-corner linked streams take 3397-3620 cycles per 64 KB chunk
// pair vs 1638-1694 alone = serial x 1.04 (MEAS_dm s10.5). Used in cost_bands.cpp mc_sets.
inline constexpr double MC_CONFLICT_K = 1.04;
// Resident activation owner (res_iter / closed A0): read barrier start -> multicast start 110-122 cycles (barrier on
// the landed pages, flush, valid set); C_RES_POST its part after the barrier, 58-70. Measured: R1 job a (p03t08) mtp_fc
// M=128 P2 zones. DESIGN §2.18 R1.
inline constexpr double C_RES_PRE = 120.0;
inline constexpr double C_RES_POST = 70.0;
// Ring owner: read barrier end -> multicast start 136-151 cycles (credit check, flush, valid set): C_RING_PRE's part
// after the barrier, serial with a landing-bound barrier. Measured: R1 job a (p03t08) k16k M=32 P1c1k1 zones. DESIGN
// §2.18 R1.
inline constexpr double C_RING_POST = 143.0;
// astream_out's page issue, RISC cycles: per page request 34.2 (DRAM) / 32.0 (L1), plus C_ROW_ISSUE 34 per (row x K
// block). Measured: W10 MEAS_dm s18.1 (A_IS zone per chunk, the zone's own ~34 taken out). DESIGN §2.3 (Ring sender),
// §2.18 N3, N4.
inline constexpr double C_PG_ISSUE_DRAM = 34.2;
inline constexpr double C_PG_ISSUE_L1 = 32.0;
inline constexpr double C_ROW_ISSUE = 34.0;
// Ring sender loop, RISC cycles outside its waits, issues and multicast: C_RING_TOP push + loop to the top flush;
// C_RA_STEP each read-ahead slot check; C_RING_PRE owner from the last read-ahead to the multicast (reserve, barrier,
// credit check, flush, valid set). Measured: W10 MEAS_dm s18.3 zone timeline (~10 per zone removed); RA1 k16k 505
// priced vs 516 measured. DESIGN §2.3 (Ring sender).
inline constexpr double C_RING_TOP = 45.0;
inline constexpr double C_RA_STEP = 70.0;
inline constexpr double C_RING_PRE = 250.0;
// Ring credit chain (W10, MEAS_dm s18.2 zones, 6 plans; DESIGN §2.3 Ring sender): the valid word reaches the first /
// last member 80 / 280 cycles after the multicast's data left (one value over 55-110 destinations); a member issues its
// credit C_MEMB_CRED 114 after its valid word (111-120); credits complete at the owner C_CRED_RET 266 after the first
// credit issue + C_CRED_RECV 10.3 per atomic (owner-serialised; probe s17.5, in situ 9.8); a lone late credit completes
// C_CRED_RET1 320 after issue (316-329); the owner starts the multicast C_CRED_SEEN 47 after credits complete (57-67
// less the zone's ~10). Measured; C_CRED_RET is the intercept left after 10.3 x nrecv (601-618 at nrecv 31).
inline constexpr double C_VALID_FIRST = 80.0;
inline constexpr double C_VALID_LAST = 280.0;
inline constexpr double C_MEMB_CRED = 114.0;
inline constexpr double C_CRED_RET = 266.0;
inline constexpr double C_CRED_RECV = 10.3;
inline constexpr double C_CRED_RET1 = 320.0;
inline constexpr double C_CRED_SEEN = 47.0;
inline constexpr double L_WR_US = 0.3;  // DRAM write barrier after the output burst, us. Measured: MEAS_dm s1 0.28-0.40
// One-way latency of a small NoC message (valid words, credits, semaphores), us: added to every chunk / forward
// arrival. PROVENANCE UNKNOWN: never measured (CONSTANTS_REGISTER: NM, [A]); a fixed time, so it does not scale with
// the clock.
inline constexpr double L_NOC_US = 0.1;
// Pack thread, cycles: bf16 pack 25 per tile + 100 per pass; fp32 pack with L1 accumulation 43.3 per tile (incl. Dst
// sync); fp32 -> bf16 copy-out 59 per tile + 370 per pass. Measured: MEAS_cp s5. C_COPY_ACC: Derived, copy 59 +
// accumulating pack 43 (not measured; CONSTANTS_REGISTER NM).
inline constexpr double C_PACK_BF16 = 25.0;
inline constexpr double C_PACK_BF16_PASS = 100.0;
inline constexpr double C_PACK_ACC = 43.3;
inline constexpr double C_COPY = 59.0;
inline constexpr double C_COPY_PASS = 370.0;
inline constexpr double C_COPY_ACC = 102.0;
// NAT: a fused bias reads one more tile per output tile (the bias row into SrcB): the SrcA unpack time of a tile,
// 16 cycles (mm_fast.h, measured for the weight tiles of any format) [A: the SrcB unpack of a bf16 tile taken equal]
// DESIGN §2.24 (NAT).
inline constexpr double C_BIAS_UNPACK = 16.0;
inline constexpr uint32_t DEPTH = 8;  // weight blocks in flight per reader; Spec: wstream arg, DESIGN §2.3
inline constexpr uint32_t ACT_AHEAD = 2;  // chunks read ahead (ACT_RA); Spec: astream_out, DESIGN §2.18 R1
// TDP activity per byte, busy core-cycle equivalents: DRAM byte 0.022, NoC-only byte 0.011, from AICLK falling 1.2 %
// per 100 GB/s of DRAM reads. Measured: MEAS_cp s3 (Slurm 217186), the slope of AICLK vs paced traffic (150-444 GB/s)
// read on the bf8 LoFi contour (0.0214 LoFi, 0.0230 HiFi4). Enters the clock solve's activity. DESIGN §1.8, §2.0.
inline constexpr double DRAM_CYC_PER_B = 0.022;
inline constexpr double NOC_CYC_PER_B = 0.011;
// FITTED: slowest core / idle ratio of a K-split partial exchange under the 32-reader load, by payload (MEAS_dm s9C:
// 364/239, 486/272, 710/340, 1083/471 cycles); an empirical load factor, applied only while a weight reader still
// streams (XCH_LOAD_T). DESIGN §2.18 N2.
inline constexpr std::array<std::pair<double, double>, 4> XCH_WORST{{{2048, 1.52}, {4096, 1.79}, {8192, 2.09}, {16384, 2.30}}};
// Off (1.0): S senders into one rectangle measured 1.2-2.9x the serial sum (MEAS_dm s10.2), not applied because
// astream_out runs its senders in lockstep and the forced L1 decode variants fit without it (s10.4).
inline constexpr double MC_SAME_RECT_K = 1.0;
// ROWS all-core activation read cap, GB/s: 110 spread readers, 2 KB interleaved pages, NoC0. Measured: probe_row.py
// (CATALOG DRM-9 388). An aggregate cap (CONSTANTS_REGISTER: COMP). DESIGN §2.6.
inline constexpr double ROWS_DRAM_GBPS = 365.0;
// ROWS wdist, cycles per strip-row request. DRAM input: in situ W_BRD / reads 79-117 (MEAS_dm s10.17); QKV found
// W_BRD holds the multicast too, so this form prices the multicast twice (kept for DRAM input, QKV-3).
inline constexpr double C_WDIST_RD = 95.0;  // ROWS wdist / request, DRAM; Measured MEAS_dm s10.17, DESIGN §2.6
inline constexpr double C_WDIST_RD_L1 = 47.0;  // ROWS wdist per request, L1 input; Measured QKV 238958, DESIGN §2.6
inline constexpr bool ROWS_L1_AGG = false;  // QKV: L1 read cap (s10.13) off; 238958 read >= 650 GB/s. DESIGN §2.6
}  // namespace C

}  // namespace ttnn::experimental::prim::automatmul::cost

namespace ttnn::experimental::prim::automatmul::cost::detail_api {

double mc_hops(const Geometry& die, const Core& sender, const std::array<uint32_t, 4>& rect, int noc);
McRes mc_resources(const Geometry& die, const Plan& pl, const std::vector<AGroup>& groups);
struct MSet {
    std::map<std::pair<int, int>, std::pair<int, double>> rk;  // (group, rect) -> (resource, cost factor)
    std::map<std::pair<int, int>, std::vector<int>> hp;        // (group, rect) -> earlier starving groups
};
MSet mc_sets(const McRes& r);
double link_load(const Geometry& die, const Plan& pl);
std::map<int, std::vector<std::pair<double, double>>> port_phases(
    const Geometry& die,
    const Plan& pl,
    const std::array<double, 8>& ch_b,
    const std::array<double, 8>& bank_eff,
    double stretch,
    const std::map<int, double>& caps);
double phase_finish(const std::vector<std::pair<double, double>>& ph, double t0, double nbytes);

}  // namespace ttnn::experimental::prim::automatmul::cost::detail_api
