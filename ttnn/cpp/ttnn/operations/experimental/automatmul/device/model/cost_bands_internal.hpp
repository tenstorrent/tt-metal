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

#include "../amm_hw.hpp"
#include "clock.hpp"
#include "cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

// _cost_bands.Consts at their defaults (source tags in _cost_bands.py)
namespace C {
// AICLK cap, GHz: the TDP clock solve starts here and lower_bound prices at it. Spec: firmware AICLK_LIMIT_MAX 1350 MHz
// (CATALOG CLK-1). DESIGN §1.8.
inline constexpr double F_MAX = 1.35;
// GDDR6 channel rate for NoC0 weight readers, GB/s per channel: 8 x 63.4 = 507 GB/s with 4 readers per channel and 16
// KB requests. Measured: CATALOG DRM-2/3 (GB/s computed from cycles at 1.35 GHz). Capped at EP_B_PER_CLK x f in
// channel_rates. DESIGN §1.4, §2.3.
inline constexpr double CH_GBPS = noc::CH_GBPS;  // FIT2 (DESIGN §2.48): one copy of the measured channel rate
// Channel rate for endpoint-row weight readers on NoC1, GB/s per channel. Measured: CATALOG DRM-7 (one run, 6 channels,
// 350.7 GB/s). DESIGN §2.3 (NoC assignment).
inline constexpr double CH_GBPS_NOC1 = 58.5;
// NoC link and DRAM endpoint port rate: one 64 B flit per AICLK cycle per link per direction. Spec: BH NoC README
// NOC_BYTES_PER_CYCLE (CATALOG NOC-1); DRM-11's x0.92 removed (DESIGN §2.0). Every link-bound term here divides by it.
inline constexpr double EP_B_PER_CLK = 64.0;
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
// the price (common to every mode, DESIGN §4 N14-5); launch_floor takes its tenth out because DISP_E includes it.
// DESIGN §2.18 BSM.
inline constexpr double REPLAY_US = 2.35;       // per execute_trace replay beyond the launch gap (not in the price)
// launch_floor = E(n) + ncb CB(n) - REPLAY_US / 10, us (n cores, ncb CBs): a program's traced period never goes below
// an empty program's, because the dispatcher writes the next launch while this one runs. Measured: the empty-program
// periods (3 kernels, argument tables, no CB) 1.076 / 1.040 / 1.175 us on 1 / 32 / 110 cores, +0.069 / +0.099 / +0.134
// us per CB (fp_model/bsm/hw/empty_pt.py, p11t03 d0), linear between the points and the last segment beyond 110 (an
// assumption). DESIGN §2.18 BSM; PRV-8 (§2.42) replaced the affine least-squares law (1.06 + 0.00055 n, CB 0.069 +
// 0.00059 n) by the points (no release or measured price moves: the floor binds on none).
inline constexpr std::array<double, 3> DISP_N{1.0, 32.0, 110.0};    // cores of the measured points
inline constexpr std::array<double, 3> DISP_E{1.076, 1.040, 1.175};  // empty program's traced period, us
inline constexpr std::array<double, 3> DISP_CB{0.069, 0.099, 0.134};  // + per CB, us
// Switch (BSM, G4): a forward round's partners get the chunk only once it has crossed its busiest NoC0 link, shared
// with the rounds of other readers that overlap it in time. Sim::closed takes the overlap as a fixed point of the
// rounds' intervals (DESIGN §2.38 step 2); the per-block simulation reads the previous clock iteration's rounds. DESIGN
// §2.18 BSM.
inline constexpr bool FWD_OVERLAP = true;       // BSM (G4): forward rounds share their busiest NoC0 link
// (FIT2b, DESIGN.md 2.48: C_PAGE_DRAM / C_PAGE_DRAM_8 removed, never read on a DRAM-input path (PAGE_NOC prices those
// pages); C_PAGE_L1 / C_PAGE_L1_8 replaced by cost_bands_sim.cpp l1_page_cyc, the page's busiest shared link)
// Output write issue on the RISC: first page 66, each further page 48 cycles (47-50). Measured: MEAS_dm s1. A member's
// writes end no earlier than its own issue (Sim::run tails).
inline constexpr double C_WPAGE0 = 66.0;
inline constexpr double C_WPAGE = 48.0;
// (FIT2b, DESIGN.md 2.48: BW_W_L1, the fitted 700 B/clk aggregate L1 write cap, replaced by the writes' busiest link,
// cost_bands_sim.cpp)
// Hops charged to a multicast from the corner opposite its NoC's start corner (its path reservation wraps the torus):
// 705-714 cycles per 16 KB = 270 + 16.06 x 27. Measured: MEAS_dm s3 (every wrong-corner rectangle measured H = 27).
// Used in cost_bands.cpp mc_hops. DESIGN §1.3, §2.3.
inline constexpr double MC_WRONG_H = 27.0;
// (FIT2b, DESIGN.md 2.48: MC_RECV_SLOW 1.2 removed. BANDS priced every multicast bare already (rings divided it out and
// multiplied it back, resident RES_LINKED used 1); ROWS' wdist_cycles prices the receiver law of N6-N8 instead.)
// Linked multicast: 16 KB = 256 flit cycles + MC_LINK_FIX + MC_LINK_DEST x D (D destinations: the acks) per packet;
// only the run's first packet reserves the path. Measured: CATALOG NOC-21 (267 + 0.9 D), confirmed MEAS_dm s10.5.
// DESIGN §2.18 (Multicast).
inline constexpr double MC_LINK_FIX = 11.0;
inline constexpr double MC_LINK_DEST = 0.9;
// Compute slowdown per K block from NoC writes landing in the computing core's L1, cycles. Measured: MEAS_cp s4 probe
// 90-110 (unpaced 16 KB writes at 44-53 B/clk). In situ BSM measured 0-66 cycles per block beyond the pair cycles where
// compute binds; 44 everywhere made ab_check worse, so 100 is kept (DESIGN §2.18 BSM, §4 BSM-5).
inline constexpr double C_BLK_NOC = 100.0;
// Channel occupancy per request beyond its bytes, cycles: NoC0 weight reads. Measured: MEAS_dm s10.6, DESIGN §2.25 (ISR).
inline constexpr double REQ_A_RD = 0.5;
// FIT2b (DESIGN.md 2.48): a NoC1 weight read's occupancy beyond its bytes, in place of REQ_A_CYC 5 (MEAS_dm s2 run A's
// placement-blind affine intercept, link sharing in it): the door's per-read floor beyond the piece's channel time
// (noc::door_read_floor, PRV-10's one saturated door: 18.04 cycles at >= 576 B, 15.8-16.5 below), at least REQ_A_RD.
// 576 B pieces (ISR-4's kv512_bf4 k2 swap) keep ~5.8 at 1.35 GHz; 1 KB and up pay REQ_A_RD. Output writes take their
// door ingest (noc::wr_door_cyc, cost_bands_sim.cpp wr_delay)
inline double req_a_rd1(double piece, double chb) {
    return std::max(REQ_A_RD, noc::door_read_floor(piece) - piece / chb);
}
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
// lower_bound charges it bare, so the bound's multicast term never exceeds the estimate's (DESIGN §2.42 PRV-1).
inline double mc_linked_cyc(int64_t nbytes, double H, double D) {
    const int64_t npk = std::max<int64_t>(1, (nbytes + PKT - 1) / PKT);
    return double(nbytes) / 64.0 + MC_FIX + MC_HOP * H + double(npk - 1) * (MC_LINK_FIX + MC_LINK_DEST * D) + 1 +
           MC_LINK_FIX + MC_LINK_DEST * D;
}
// (FIT2b, DESIGN.md 2.48: C_RD1_16K 811 and FWD_CYC_16K 370, MEAS_dm s9B's in-situ composites, replaced in
// cost_bands_sim.cpp by rd1_us (the one-in-flight read's round trip with its channel streaming) and fwd_cyc /
// fwd_ack_cyc (each packet's issue and flits, the round's write barrier))
// K-split partial unicast to band 0 while idle: XCH_FIX + XCH_PER_2K per 2 KB (33 per 2 KB = 62 B/clk, about the link).
// Measured: MEAS_dm s9C. (FIT2b, DESIGN.md 2.48: XCH_SEM 220, an estimate of the trailing semaphore write, and
// XCH_WORST, s9C's loaded / idle ratios, replaced in xch_cycles by the atomic's trip and the flow's link share.)
inline constexpr double XCH_FIX = 205.0;
inline constexpr double XCH_PER_2K = 33.0;
// (FIT2b, DESIGN.md 2.48: MC_RR_SPLIT_K 1.17, s10.5's stacked 'split' ratio, replaced by cost_bands_sim.cpp soft_kf, the
// stall measured per packet on exabox 290775)
// (FIT2b, DESIGN.md 2.48: MC_CONFLICT_K 1.04 removed: conflicting far-corner linked streams run serially, mc_sets
// factor 1; the 4 % over the serial sum, MEAS_dm s10.5, has no mechanism)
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
// credit C_MEMB_CRED 114 after its valid word (111-120); credits complete at the owner (cred_ret_cyc) after the first
// credit issue + C_CRED_RECV 10.3 per atomic (owner-serialised; probe s17.5, in situ 9.8); a lone late credit completes
// C_CRED_RET1 320 after issue (316-329); the owner starts the multicast C_CRED_SEEN 47 after credits complete (57-67
// less the zone's ~10). Measured. (FIT2b, DESIGN.md 2.48: C_CRED_RET 266, the intercept left after 10.3 x nrecv,
// replaced by cost_bands_sim.cpp cred_ret_cyc, the farthest member's credit atomic: 269-278 on the measured shapes.)
inline constexpr double C_VALID_FIRST = 80.0;
inline constexpr double C_VALID_LAST = 280.0;
inline constexpr double C_MEMB_CRED = 114.0;
inline constexpr double C_CRED_RECV = 10.3;
inline constexpr double C_CRED_RET1 = 320.0;
inline constexpr double C_CRED_SEEN = 47.0;
inline constexpr double L_WR_US = 0.3;  // DRAM write barrier after the output burst, us. Measured: MEAS_dm s1 0.28-0.40
// One-way latency of a small NoC message (valid words, credits, semaphores), us: added to every chunk / forward
// arrival. PROVENANCE UNKNOWN: never measured (CONSTANTS_REGISTER: NM, [A]); a fixed time, so it does not scale with
// the clock.
inline constexpr double L_NOC_US = 0.1;
// Pack thread, cycles: bf16 pack 25 per tile + 100 per pass; fp32 pack with L1 accumulation 43.3 per tile (incl. Dst
// sync); fp32 -> bf16 copy-out 59 per tile + 370 per pass. Measured: MEAS_cp s5. C_COPY_ACC (K-split copy-add, per
// partial tile): Derived (FIT2c, DESIGN §2.48), the partial tile's SrcA unpack (16, mm_fast.h's one-core probe, any
// format) + the copy 59 + the accumulating pack 43.3 = 118.3; in situ QKV zones (fp_model/qkv/tail.py) 124 per tile
// for one 4-tile partial (164-182 for 1-tile partials: the per-partial pass, not priced). Was 102 (copy + pack, the
// unpack left out).
inline constexpr double C_PACK_BF16 = 25.0;
inline constexpr double C_PACK_BF16_PASS = 100.0;
inline constexpr double C_PACK_ACC = 43.3;
inline constexpr double C_COPY = 59.0;
inline constexpr double C_COPY_PASS = 370.0;
inline constexpr double C_COPY_ACC = 16.0 + C_COPY + C_PACK_ACC;
// TINY2 (DESIGN.md 2.78): the spill window's accumulating pack of an 8 / 16-row fp32 partial tile. K (stamped): the
// one-core probe QB2 292943 (pack vs no-pack ablation, a 1 x 8 subblock of th-row tiles, HiFi2, KB 4): 18.8 (8 rows) /
// 26.1 (16 rows) cycles per tile, against 43.3 for a 32-row tile (C_PACK_ACC, MEAS_cp s5; the packer moves th / 32 of
// the bytes)
inline double pack_acc_cycles(uint32_t th) {
    return !hw::tiny_pair_on() ? C_PACK_ACC : (th <= 8 ? 18.8 : (th <= 16 ? 26.1 : C_PACK_ACC));  // (TINY10 hook TINY_PAIR=0)
}
// TINY16 (DESIGN.md 2.97 TINY16, from BND1's Galaxy 298815 zones): in the spill loop the pack of subblock s runs after its
// commit on the other Dst half while subblock s + 1's math runs, so a window's pack is hidden behind the math: the
// subblock period is its math plus the Dst handoff C_PACK_HO (measured math -> period 348 -> 410, 1523 -> 1595, 2440 ->
// 2506, 1691 -> 1767 cycles: 62 / 72 / 66 / 76, mean 69; bf4 / bf8 / bf16, 8 / 16-row, 1 x 6 - 1 x 8 subblocks), plus
// whatever of the pack the math does not cover. Applied in the cross re-price on th-row tiles (TINY12's scope, where
// the pack and pair terms were measured); the BANDS walk (head scope) keeps the serial pack. Debug hook BANDS_PO=0: the
// serial pack (A / B only). psub: the subblock's pack (its tiles x pack_acc_cycles), msub: its math in the window
inline constexpr double C_PACK_HO = 69.0;
bool pack_overlap(uint32_t th);
inline double spill_pack_win(uint32_t th, uint32_t m_r, uint32_t wd, uint32_t sbh, uint32_t sbw, double msub) {
    if (!pack_overlap(th)) {
        return double(int64_t(m_r) * wd) * pack_acc_cycles(th);
    }
    const double nsub = double(m_r / sbh) * double(wd / sbw);
    const double psub = double(sbh * sbw) * pack_acc_cycles(th);
    return nsub * (C_PACK_HO + std::max(0.0, psub - msub));
}
// NAT: a fused bias reads one more tile per output tile (the bias row into SrcB): the SrcA unpack time of a tile,
// 16 cycles (mm_fast.h, measured for the weight tiles of any format) [A: the SrcB unpack of a bf16 tile taken equal]
// DESIGN §2.24 (NAT).
inline constexpr double C_BIAS_UNPACK = 16.0;
inline constexpr uint32_t DEPTH = 8;  // weight blocks in flight per reader; Spec: wstream arg, DESIGN §2.3
inline constexpr uint32_t ACT_AHEAD = 2;  // chunks read ahead (ACT_RA); Spec: astream_out, DESIGN §2.18 R1
// R2D4 (DESIGN.md 2.63): GATHER's sender keeps up to 4 of its chunks in flight (l1s_astream.cpp `in_flight < 4`), all
// issued before its first barrier. Spec: l1s_astream.cpp
inline constexpr uint32_t GATHER_AHEAD = 4;
// Off (1.0): S senders into one rectangle measured 1.2-2.9x the serial sum (MEAS_dm s10.2), not applied because
// astream_out runs its senders in lockstep and the forced L1 decode variants fit without it (s10.4).
inline constexpr double MC_SAME_RECT_K = 1.0;
// (FIT2b, DESIGN.md 2.48: ROWS_DRAM_GBPS 365, probe_row.py's aggregate cap, replaced in cost_rows.cpp by the channels'
// rate per page and the doors' ejection)
// ROWS wdist, cycles per strip-row request (FIT2b: C_WDIST_RD 95, DRAM input's in-situ composite that held the multicast
// too, removed: both inputs take the loop's per-request cost and the multicast apart, cost_rows.cpp wdist_cycles)
inline constexpr double C_WDIST_RD_L1 = 47.0;  // ROWS wdist per request, L1 input; Measured QKV 238958, DESIGN §2.6
inline constexpr bool ROWS_L1_AGG = false;  // QKV: L1 read cap (s10.13) off; 238958 read >= 650 GB/s. DESIGN §2.6
}  // namespace C

// CAL2 (DESIGN §2.72): clk::in0_k of the call's activation format (bytes per datum of its 32-row tiles)
inline double in0_k_of(const CostEpi& epi) { return clk::in0_k(double(hw::dt_tile_bytes(epi.idt, 32)) / 1024.0); }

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
