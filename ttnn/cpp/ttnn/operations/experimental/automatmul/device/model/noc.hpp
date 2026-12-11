// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The shared first-principles data-movement model of a Blackhole die (port of _noc.py, N1): geometry and routes,
// request head-of-line blocking (N9 / N10), round-robin shares (N11 / N12), closed forms for reads / multicast /
// credits, max-min and port-fair link sharing, fabric streams (N7). Units: AICLK cycles, bytes, B/clk.
// Python's dict insertion order is kept wherever it decides an iteration (flows are given in order; results come back
// in that order). The transaction simulator (_noc.Sim) is not ported: no planner calls it.

#pragma once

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
inline constexpr int GX = 17, GY = 12;
inline constexpr int FLIT = 64;
inline constexpr double LINK_B = 64.0;
inline constexpr int PKT_MAX = 16384;
inline constexpr int L_INJ = 5, L_HOP = 9, L_EJ = 5;
inline constexpr int T_SVC_L1 = 40, T_SVC_DRAM_X = 132;
inline constexpr double CH_GBPS = 63.3;
// PWR (DESIGN.md 2.33 round 16; probe WRDOOR, exabox 273432, QB2 p02t05 d0 / d1, one door on NoC0 and on NoC1): a DRAM
// door takes a write page in WR_PKT_CYC + WR_FLIT_DOOR_CYC x flits AICLK cycles (flits = page bytes / 64 + the header):
// 2048 / 1088 / 576 B pages 47.7 / 27.8 / 17.4 cycles. The writers' door constants are 2 KB pages' (WR_DOOR_CYC); a page
// of other size takes wr_page_scale(bytes) of it (not bytes / 2048: the per-packet part does not shrink with the page)
inline constexpr double WR_PKT_CYC = 4.22, WR_FLIT_DOOR_CYC = 1.315;
inline double wr_page_scale(double page_bytes) {
    const double fl = double(int64_t((page_bytes + 63.0) / 64.0)) + 1.0;
    return (WR_PKT_CYC + WR_FLIT_DOOR_CYC * fl) / (WR_PKT_CYC + WR_FLIT_DOOR_CYC * 33.0);
}
inline constexpr double REQ_A = 5.0;
// the DRAM door read model shared by the 1D il read and the 2D strip read (_noc.door_read_cycles; CMO round 4)
inline constexpr double T_REQ_MIN = 18.0;
inline constexpr int DOOR_RD = 8, DOOR_HOL_N = 20000;
inline constexpr double C_ISS_FLOOR = 32.0;
inline constexpr double C_ROW = 34.0;
inline constexpr double PR_HOP = 16.06, PKT_GAP = 11.0, PR_FIX = 2.0, ACK = 0.9;
inline constexpr double ATOM_TGT = 10.3, C_ATOM_ISS = 25.0, SMALL_PKT = 104.0;
inline constexpr int N_VC_RESP = 4, N_VC_REQ = 4, K_RESP = 1, DOOR_KRESP = 1;
inline constexpr double REQ_DOOR_ACC = 6.5;
inline constexpr int N_REQ_VC = 4, REQ_VC_BUF = 16;
// ISR-6: ttsim-private noc_perf.h (BH router, fitted to the RTL): a link with NOC_LOW credits in use sends on a VC only
// once all of its credits are back; a credit is back NOC_CREDIT cycles after its flit left the next router
inline constexpr int NOC_LOW = 48, NOC_CREDIT = 7;
inline constexpr int ETH_Y = 1, ETH_PKT_FLITS = 65;
inline constexpr std::array<XY, 8> EP_NOC0{{{0, 11}, {0, 2}, {0, 9}, {0, 5}, {9, 11}, {9, 3}, {9, 8}, {9, 6}}};
inline constexpr std::array<XY, 8> EP_NOC1{{{0, 1}, {0, 10}, {0, 4}, {0, 7}, {9, 1}, {9, 10}, {9, 4}, {9, 7}}};
inline constexpr std::array<int, 14> PHYS_TENSIX_COLS{1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
inline constexpr std::array<int, 14> ETH_X{1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10};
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

double ch_bclk(double f_ghz);

// physical positions of the logical worker grid (harvest)
struct Die {
    std::vector<int> phys_x;
    int gx = 11, gy = 10;
    explicit Die(std::optional<std::vector<int>> phys_x = std::nullopt, int east_anchor = 7, int gx = 11, int gy = 10);
    XY phys(int x, int y) const { return {phys_x[x], y + 2}; }
};

int hops(int noc, XY src, XY dst);
Route route(int noc, XY src, XY dst);

std::vector<int> req_dateline(int noc, const Route& rt);
// {(i, door)} sorted
std::vector<std::pair<int, XY>> req_crossings(int noc, const std::vector<std::pair<XY, XY>>& flows);
// door -> vc, doors sorted
std::map<XY, int> assign_vcs(int noc, const std::vector<std::pair<XY, XY>>& flows, int nvc = N_REQ_VC);
// flow index -> cycles (only flows that wait)
std::map<int, double> hol_waits(
    int noc,
    const std::vector<std::pair<XY, XY>>& flows,
    const std::vector<int>& vcs,
    const std::vector<double>& outstanding,
    const std::map<XY, double>& piece_cyc,
    double acc = REQ_DOOR_ACC,
    bool mutual = false,
    bool merge = false);
std::vector<double> rr_shares(int noc, const std::vector<XY>& srcs, XY door);

struct DoorFlow {
    std::string input = "row";
    double out = 0, nbytes = 0, hw = 0;
    std::optional<double> cap;
};
std::vector<double> door_share(double rate_bclk, const std::vector<DoorFlow>& flows, double acc = REQ_DOOR_ACC);

std::string in_port(int noc, XY src, XY dst);
int rect_span(const std::array<int, 4>& rect);
XY mc_start(int noc, const std::array<int, 4>& rect);
int mc_hops(int noc, XY src, const std::array<int, 4>& rect);
Route mc_tree(int noc, XY src, const std::array<int, 4>& rect, const std::vector<XY>& dests);

int64_t flits(double nbytes);
// a door column's request FIFO head-of-line: the fraction of the door rate each of k busy doors delivers
double door_hol_frac(int k, int cap = DOOR_RD, int n = DOOR_HOL_N);
// AICLK cycles one door spends on one read of nbytes with k doors of its column busy
double door_read_cycles(double nbytes, double f_ghz, int k = 1);
double lat_oneway(double h);
double lat_read(int noc, XY reader, XY target, double nbytes = 2048, bool dram = false, double c_iss = C_ISS_FLOOR);
double mc_packet(double nbytes = PKT_MAX, double H = 0, double D = 1, bool reserve = true, bool posted = false);
double mc_linked_run(double nbytes, double H, double D, bool posted = false);
double mc_unlinked(double nbytes, double H, double D);
double credit_chain(double nrecv, double h_valid = 0, double react = 49.0);

// flows: (links, rate cap / demand) in the caller's order; results in that order
using Flows = std::vector<std::pair<Route, double>>;
std::vector<double> maxmin(const Flows& flows, const Caps& cap = {});
// water-fill cap over demands (in the caller's order) -> shares in that order
std::vector<double> fill(double cap, const std::vector<double>& demands);
std::vector<double> portfair(const Flows& flows, const Caps& cap = {}, int iters = 40);
// PSF step 3 (DESIGN.md 2.36): max-min rates by progressive filling, exactly: every unfrozen flow's rate rises
// together; a link that fills freezes its unfrozen flows, a flow also freezes at its demand. At most one step per
// link. At a link that fills, every port is within its port-fair share of the rates it then carries (the ports'
// totals sum to the capacity), so the port-fair rule freezes the same flows; portfair's damped iteration instead
// settles on one point of a continuum of port-fair fixed points (DESIGN.md 2.36).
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
double level(double cap, const std::vector<double>& others_sorted);
// paths / sizes in the caller's order -> (time the last flow lands, landing time per flow; -1 for flows of 0 bytes)
std::pair<double, std::vector<double>> portfair_finish(
    const std::vector<Route>& paths, const std::vector<double>& sizes, const Caps& cap, int iters = 40, double tol = 1e-3);

XY eth_core(int ch);
struct EthStream {
    XY worker;
    int ch = 0, noc = 0;
    double loop_us = 0;
};
std::vector<double> eth_stream_times(const std::vector<EthStream>& streams, double f_ghz = 1.35, double pkt_bytes = 4096);

}  // namespace ttnn::experimental::prim::automatmul::noc
