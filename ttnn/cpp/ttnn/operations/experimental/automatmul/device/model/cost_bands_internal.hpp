// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// cost_bands.cpp's helpers that cost_bands_sim.cpp uses (not part of the model's API).

#pragma once

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::cost {

// _cost_bands.Consts at their defaults (source tags in _cost_bands.py)
namespace C {
inline constexpr double F_MAX = 1.35;
inline constexpr double CH_GBPS = 63.4;
inline constexpr double CH_GBPS_NOC1 = 58.5;
inline constexpr double EP_B_PER_CLK = 64.0;
inline constexpr double L_DRAM_US = 1.3;
inline constexpr double L_L1_US = 0.25;
inline constexpr double L_PAGE_DRAM_US = 0.5;
// per call (BSM): a traced call's period = the launch gap + the kernel span
inline constexpr double T_LAUNCH_CYC = 911.0;   // last core's end -> next program's kernels start
inline constexpr double T_PRE_W_CYC = 330.0;    // wstream kernel start -> its first request
inline constexpr double ROWS_FIXED_US = 1.45;   // ROWS: the old T_GAP + T_START, kept (no ROWS program stamped)
inline constexpr double REPLAY_US = 2.35;       // per execute_trace replay beyond the launch gap (not in the price)
inline constexpr double DISP_E0 = 1.06;         // empty program's traced period (launch_floor) ...
inline constexpr double DISP_E1 = 0.00055;      //   + per core
inline constexpr double DISP_CB0 = 0.069;       //   + per CB
inline constexpr double DISP_CB1 = 0.00059;     //   + per CB and core
inline constexpr double WR_DOOR_CYC = 45.8;    // BSM2: a DRAM door passes one 2 KB write per 45.8 AICLK (CLK W1)
inline constexpr bool FWD_OVERLAP = true;       // BSM (G4): forward rounds share their busiest NoC0 link
inline constexpr double C_PAGE_DRAM = 78.5;
inline constexpr double C_PAGE_DRAM_8 = 88.0;
inline constexpr double C_PAGE_L1 = 77.0;
inline constexpr double C_PAGE_L1_8 = 73.0;
inline constexpr double C_WPAGE0 = 66.0;
inline constexpr double C_WPAGE = 48.0;
inline constexpr double BW_W_DRAM = 236.0;
inline constexpr double BW_W_L1 = 700.0;
inline constexpr double MC_WRONG_H = 27.0;
inline constexpr double MC_RECV_SLOW = 1.2;
inline constexpr double MC_LINK_FIX = 11.0;
inline constexpr double MC_LINK_DEST = 0.9;
inline constexpr double C_BLK_NOC = 100.0;
inline constexpr double REQ_A_CYC = 5.0;  // writes (out_tail); weight reads use REQ_A_RD (ISR)
inline constexpr double REQ_A_RD = 0.5;   // ISR: weight read channel occupancy beyond its bytes (MEAS_dm s10.6)
inline constexpr double REQ_B = 47.0;
inline constexpr double C_ISS_ROW = 32.0;     // ISR: wstream's division-free row loop (poll floor, disassembly)
inline constexpr double C_ISS_PIECE = 238.0;  // ISR: wstream's generic piece loop (6-7 divu / remu per piece) [M]
inline constexpr double T_RESP_MIN = 32.0;    // ISR: min AICLK per response at a door with > N_VC_RESP readers [M]
inline constexpr double MC_FIX = 14.0;
inline constexpr double MC_HOP = 16.06;
inline constexpr double UC_FIX = 12.0;
inline constexpr double C_RD1_16K = 811.0;
inline constexpr double FWD_CYC_16K = 370.0;
inline constexpr double XCH_FIX = 205.0;
inline constexpr double XCH_PER_2K = 33.0;
inline constexpr double XCH_SEM = 220.0;
inline constexpr double MC_RR_SPLIT_K = 1.17;
inline constexpr double MC_CONFLICT_K = 1.04;
inline constexpr double C_RES_PRE = 120.0;
inline constexpr double C_RES_POST = 70.0;
inline constexpr double C_RING_POST = 143.0;
inline constexpr double C_PG_ISSUE_DRAM = 34.2;
inline constexpr double C_PG_ISSUE_L1 = 32.0;
inline constexpr double C_ROW_ISSUE = 34.0;
inline constexpr double C_RING_TOP = 45.0;
inline constexpr double C_RA_STEP = 70.0;
inline constexpr double C_RING_PRE = 250.0;
inline constexpr double C_VALID_FIRST = 80.0;
inline constexpr double C_VALID_LAST = 280.0;
inline constexpr double C_MEMB_CRED = 114.0;
inline constexpr double C_CRED_RET = 266.0;
inline constexpr double C_CRED_RECV = 10.3;
inline constexpr double C_CRED_RET1 = 320.0;
inline constexpr double C_CRED_SEEN = 47.0;
inline constexpr int PKT = 16384;
inline constexpr double L_WR_US = 0.3;
inline constexpr double L_NOC_US = 0.1;
inline constexpr double C_PACK_BF16 = 25.0;
inline constexpr double C_PACK_BF16_PASS = 100.0;
inline constexpr double C_PACK_ACC = 43.3;
inline constexpr double C_COPY = 59.0;
inline constexpr double C_COPY_PASS = 370.0;
inline constexpr double C_COPY_ACC = 102.0;
// NAT: a fused bias reads one more tile per output tile (the bias row into SrcB): the SrcA unpack time of a tile,
// 16 cycles (mm_fast.h, measured for the weight tiles of any format) [A: the SrcB unpack of a bf16 tile taken equal]
inline constexpr double C_BIAS_UNPACK = 16.0;
inline constexpr uint32_t DEPTH = 8;
inline constexpr uint32_t ACT_AHEAD = 2;
inline constexpr double DRAM_CYC_PER_B = 0.022;
inline constexpr double NOC_CYC_PER_B = 0.011;
inline constexpr std::array<std::pair<double, double>, 4> XCH_WORST{{{2048, 1.52}, {4096, 1.79}, {8192, 2.09}, {16384, 2.30}}};
inline constexpr double MC_SAME_RECT_K = 1.0;
inline constexpr double ROWS_DRAM_GBPS = 365.0;
inline constexpr double C_WDIST_RD = 95.0;     // DRAM input (QKV-3)
inline constexpr double C_WDIST_RD_L1 = 47.0;  // QKV: L1 input
inline constexpr bool ROWS_L1_AGG = false;     // QKV: the all-core L1 activation read cap (s10.13) off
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
