// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The fused collectives' planning and pricing (port of _ccl.py's device-free part, X8 state): the ring's worker
// placement (free_cores, distinct_row_cores, rx_door_links, choose_workers), the 2D plans of the fused programs
// (plan_2d), and the path prices (price_ag, price_rs, price_rsd, rs_prices) with their choices (choose_ag, choose_rs).
// Inputs that come from the mesh on device (the Ethernet channel of each (die, direction, link), the link count) are
// a RingGeo, so the parity harness (parity/ccl_ref.py, cpp/ccl_replay.cpp) runs them without one.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../automatmul_weight_layout.hpp"
#include "../model/clock.hpp"
#include "../model/cost2d.hpp"
#include "../model/cost_bands.hpp"
#include "../model/noc.hpp"
#include "../model/planner.hpp"

namespace ttnn::experimental::prim::automatmul::ccl {

inline constexpr uint32_t N = 4;  // dies on the ring
inline constexpr uint32_t ILV = 2;
inline constexpr uint32_t SEGK_MIN_PKTS = 48;
// GCL12 (DESIGN.md 2.100): forwarding per K block on a 2D torus ring: each forwarded segment of a K block waits for its
// upstream segment's last packet (the flushed increment, a hop, the first read): us per forwarded segment start at
// F_LOOP_GHZ [M] (zone stamps 298182, l70_ff2 bf16 S 1024, ring of 4: the longest gather span 112.1 us per K block
// against 105.7 per chunk, 7 K blocks)
inline constexpr double FWD_BUBBLE_US = 0.9;
inline constexpr uint32_t GATE_BASE = 4, RS_GATE = 4, RS_CB = 8, STASH_CB = 12, RS1_MIN_BLOCKS = 4;
// KRN (DESIGN.md 2.41): the 2D writers' fence scratch under XRS_SIG (ccl_program.cpp program_2d)
inline constexpr uint32_t FENCE_CB = 13;
inline constexpr uint32_t WORKER_SEM_BASE = 7;
inline constexpr double XRD_LOOP_US = 0.126;
inline constexpr double XRD_RD_ISSUE_US = 0.10, XRD_RD_NOC1_US = 0.11, XRD_RD_NOC0_US = 0.006, XRD_SND_US = 0.17;
inline constexpr double XRS_SND_US = 0.19, XRS_RD_US = 0.19;
inline constexpr std::array<double, 2> XRS_RET_US{0.021, 0.026};
inline constexpr double T_PKT_US = 0.227, T0_US = 4.0, T_LOC_US = 0.08;
// GCL: one 4 KB fabric packet's wire time on a 400 Gb/s Ethernet port (~52 GB/s measured line rate, X1) [A: the
// router's own loop at the call's AICLK is not priced]
inline constexpr double T_WIRE_US = 4160.0 / 52.0e3;
// GCL7 (DESIGN.md 2.83): a fabric link's time per packet, AICLK cycles [H: tt-metal's test_tt_fabric, Linear, one
// sender, one link, 20011 packets per point, Galaxy a09u20 at 1337-1350 MHz (job 295539); the NoC and most of the
// Ethernet tile run on AICLK]: a multicast hop forwards one packet per FAB_FWD_CYC (multicast over 7 hops at 256 /
// 1024 / 2048 B payloads: 149.2 / 149.5 / 150.0 cycles, against 117 unicast), and a link moves FAB_LINK_C0 +
// FAB_LINK_CPB x payload bytes per packet (4096 / 4352 B payloads: 232.7 / 246.4 cycles, unicast and multicast alike);
// seven multicast streams merged on one link (all_to_all on the line) move 230.8 cycles per 4 KiB packet: no further
// arbitration cost
inline constexpr double FAB_FWD_CYC = 150.0, FAB_LINK_C0 = 12.8, FAB_LINK_CPB = 13.743 / 256.0;
// GCL9 (DESIGN.md 2.89): the same tests under FABRIC_2D (topology Mesh, 80 B header; Galaxy a09u20, job 296582): a
// multicast hop forwards one packet per FAB_FWD_CYC_2D (7 hops at 256 / 1024 / 2048 B: 180.9 / 182.8 / 187.2 cycles;
// unicast 7 hops 164.0 / 167.0 / 171.1, 1 hop 126.7 / 128.6 / 131.5), and the link moves the 1D law's bytes (4096 /
// 4352 B: 229.8 / 242.6 cycles, unicast and multicast, scatter and fused increment alike: within 1.5 % of 1D, the
// larger header costing nothing measurable) [H]
inline constexpr double FAB_FWD_CYC_2D = 187.2;
// the busiest link's time per packet of a multicast stream crossing it at AICLK f GHz (payload bytes)
double mc_link_us(uint32_t payload_bytes, double f_ghz, uint32_t hdr_b = 0);  // GCL9: hdr_b = RingGeo::hdr_b
// X9: FusedAG's workers (gather mode) priced with the gather's own loops
inline constexpr double XAG_SND_US = 0.161, XAG_RD_US = 0.21;
inline constexpr std::array<double, 2> XAG_RET_US{0.0, 0.0};
// GCL3 (DESIGN.md 2.55): 4-tile gather packets (xag_common.h XAG_TPP). FAB_PAYLOAD_B: the BH fabric's packet payload
// (erisc_datamover_builder.hpp default_packet_payload_size_bytes) [S]; FAB_HDR_B: the 1D packet header
// (LowLatencyPacketHeaderT<0>) [S]. The gather loops at 1 / 4 tiles per packet are priced as the stamped 2-tile loops
// (XAG_RD_US / XAG_SND_US) times the ratio of the instruction counts of their typical per-packet paths, counted from the
// disassembly of each build (K, DESIGN 2.48; riscv-tt-elf-g++ -O2 of xag_rd / xag_wr with the Galaxy gdn_out kernel's
// CT args, scratchpad gcl3/dis, cnt.py), on the same NoC with the same read commands per tile: reader with one read
// command per tile (NoC0, or a NoC1 tile <= 1 KiB): 101 / 163 / 235 instructions at 1 / 2 / 4 tiles; each further 1 KiB
// command per tile of a NoC1 reader under the fabric bit (amm_rd1.h; bf16 / bf8 tiles 2 commands, fp32 4): + 25.67 /
// 25 / 16.5 (140 -> 178 for fp32, 163 -> 213, 235 -> 301); sender 140 / 153 / 204, + 93 for the 4-tile packets'
// separate increment once per CH = 8 packets. The 2-tile prices are unchanged.
inline constexpr uint32_t FAB_PAYLOAD_B = 4352, FAB_HDR_B = 48;
inline constexpr std::array<double, 5> XAG_RD_INS{0, 101, 163, 0, 235};
inline constexpr std::array<double, 5> XAG_RD_CMD_INS{0, 77.0 / 3.0, 25, 0, 16.5};
inline constexpr std::array<double, 5> XAG_SND_INS{0, 140, 153, 0, 204};
inline constexpr double XAG4_INC_INS = 93, XAG_CH = 8;
// GCL3: the 4-tile reader's row form (XAG_ROW4): 199 counted instructions with one command per tile, + 14.75 per further
// NoC1 command per tile (258 for bf8 on NoC1)
inline constexpr double XAG_RD_INS4R = 199, XAG_RD_CMD_INS4R = 14.75;
// GCL13 (DESIGN.md 2.109): the 2-tile reader's row form (XAG_ROW2: the packet's tiles are columns c, c + 1 of one K-block
// row, one bank and offset per packet; the plain header built once per slot), counted as above (riscv-tt-elf-g++ -O2 of
// xag_rd with QB2 flux_o S 8192's CT args, the typical path walked: no wrap, no increment, the retire taken; scratchpad
// gcl13/dis walk.py): per-tile cursor form 154 / 161 (own / forwarded packet) on NoC0, 189 / 197 on NoC1; row form 124 /
// 125 on NoC0, 159 / 161 on NoC1. The row form is priced as the stamped loop times the counted ratio on NoC0 (a forward
// worker's 2 own : 1 forwarded packets: 124.3 / 156.3 of 163 = 130), and each further NoC1 command per tile as before
// (the two forms count the same 35 per packet for the 2 extra commands)
inline constexpr double XAG_RD_INS2R = 130, XAG_RD_CMD_INS2R = 25;
// GCL14 (DESIGN.md 2.109): the mixed sender NoCs' two per-direction packet times, measured [M] (QB2 J1b
// t20261221T074726_GCL14, qb2-120-p02t03, flux_o bf16 S 8192, zone xe0 = rows + CCL_XNOC=0, even split; AICLK cycles,
// 4 dies x 2 workers each): the direction whose senders use NoC0 runs its row-form reader on NoC1 with the 1 KiB split
// at 261.8-263.2 cycles per packet (counted form 306: the stamp's cycles per instruction over-charge the split's
// commands); the direction whose two senders share an Ethernet-row route with each other and the router's NoC1 door
// writes (one stream fewer than X8-1's M1 trigger, so not T_PKT_US's 306) at 267.8-271.1; at the one-column placement
// (zone xa0: row + CCL_XNOC=0) the two NoC0 senders sharing their route at 275.6-279.8 (X3's cap is 3-4 streams)
inline constexpr double XAG_MIX_RD1_CYC = 262.6, XAG_MIX_S1_CYC = 269.8, XAG_MIX_S0_CYC = 277.7;
// GCL13 (DESIGN.md 2.109): price_ag's in0 K block search bound under kbw_free (tiles; the weight's kbw is always searched)
inline constexpr uint32_t KFREE_IBW_MAX = 16;

// the gather's tiles per packet: 4 where 4 x-tiles fit the payload (bf8_b, bf4_b), every sub-block's tile count is a
// multiple of 4 (each row chunk's rows x kbw) and the gather is store-and-forward (the multicast gather keeps 2: its
// increments ride the fused 2-chunk header); else 2. Debug hook CCL_TPP=2 forces 2 (A / B).
uint32_t gather_tpp(uint32_t tb, uint32_t Ktl, uint32_t kbw, const std::vector<uint32_t>& row_ends, bool mc);
// GCL3: the 4-tile reader's row form (XAG_ROW4: a packet's tiles are consecutive pages, kbw % 4 == 0); debug hook
// CCL_ROW4=0 keeps the per-tile cursor form
bool gather_row4(uint32_t tpp, uint32_t kbw);
// GCL3: the gather reader's per-packet time (us at F_LOOP_GHZ) at tpp tiles of tb bytes on NoC rd_noc (counted)
double gather_rd_us(uint32_t tpp, uint32_t tb, int rd_noc, bool row4 = false, bool row2 = false);
// the NoC flits of one gather packet (header + tpp tiles of tb bytes)
int gather_pkt_flits(uint32_t tpp, uint32_t tb);
// X9: the worker / fabric constants are cycles timed at F_LOOP_GHZ: at AICLK f each takes us x F_LOOP_GHZ / f; the call's
// clock is the TDP contour's at the activity of its matmul (CLK_WINDOW "matmul")
inline constexpr double F_LOOP_GHZ = 1.35;
inline constexpr bool CLK_WINDOW_MATMUL = true;
inline constexpr double WR_DOOR_CYC = 45.8;  // _mode1d.WR_DOOR_CYC (a DRAM door ingests one 2 KB write per 45.8 AICLK)
inline constexpr std::array<uint32_t, 3> XRD_CBS{24, 25, 26};
inline constexpr uint32_t XRD_NSP = 24, XRD_DEPTH = 8, XRD_NSO = 8;
inline constexpr uint32_t L1_CB_BUDGET_2D = 1400 * 1024;
// GCL2 (DESIGN.md 2.52): the CB room of the device a collective is planned for (ccl_ops sets it from the allocator,
// as native_matmul's cb_room: the L1 below the lowest occupied address, e.g. the argument-table store), less the 2D
// writers' fence CB (FENCE_CB, 128 B on every core, added by program_2d). The fused programs' CB budget (plan_2d, the
// RS stash) is min(L1_CB_BUDGET_2D, this); unset (offline): L1_CB_BUDGET_2D, as before
uint32_t ccl_cb_budget();
struct CclRoomScope {
    std::optional<uint32_t> old;
    explicit CclRoomScope(std::optional<uint32_t> room);
    ~CclRoomScope();
    CclRoomScope(const CclRoomScope&) = delete;
    CclRoomScope& operator=(const CclRoomScope&) = delete;
};
inline constexpr double INF = std::numeric_limits<double>::infinity();
inline constexpr std::pair<uint32_t, uint32_t> GRID{11, 9};  // the fused programs' matmul grid (row 9 left free)

// The ring as the model needs it: links per neighbour pair, the Ethernet channel of each (die, dir, link) (dir 0
// forward r -> r + 1, 1 backward), the full worker grid.
struct RingGeo {
    uint32_t L = 2;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, int> eth;
    uint32_t fx = 11, fy = 10;
    // GCL (2026-12-01): the group the collective runs over, one line of a mesh axis: n dies, a ring when the fabric
    // connects its ends (rank n - 1 and 0 are fabric neighbours), else a line. eth then holds only the existing
    // (die, dir) neighbours. QB2's (1, 4) ring is n = 4, ring.
    uint32_t n = N;
    bool ring = true;
    uint32_t groups = 1;  // the axis' groups (eth keyed by group * n + rank): placement prices take the worst die
    bool galaxy = false;  // GCL: a Galaxy's groups (the split RS takes tt-metal's RS as measured there)
    // GCL9 (DESIGN.md 2.89): a 2D fabric config (FABRIC_2D, the 2D tori) whose groups are fabric neighbour chains: the
    // gather kernels route their packets with the 2D header (XAG_F2D); the reduce-scatter stays tt-metal's (as before)
    bool f2d = false;
    uint32_t hdr_b = 0;  // GCL9: the 2D fabric's packet header bytes (0: the 1D header, FAB_HDR_B)
    // GCL13 (DESIGN.md 2.109): the fabric runs bubble flow control on its rings (a ring / torus fabric config: tt-metal's
    // FabricContext bubble_flow_control_enabled_), so a packet the routers forward around a ring cannot deadlock. QB2
    // under FABRIC_1D runs its 4-die ring over the folded wrap links without it: only 1-hop packets there
    bool bfc = false;
};

std::vector<uint32_t> ring_order(uint32_t r);

// GCL: every group but the 4-die ring runs the general gather kernels (XAG_GEN; QB2's programs stay as they were)
bool gen(const RingGeo& g);
// GCL13 (DESIGN.md 2.109): the 4-die ring's multicast gather runs the general gather kernels too (XAG_GEN + XAG_MC with
// n = 4); its store-and-forward gather keeps X2's programs. gen_of: whether a gather of kind mc on g is the general one
bool gen_of(const RingGeo& g, bool mc);
// GCL13 (DESIGN.md 2.109): a 4-die 1D ring (QB2's; a Galaxy axis-1 ring only under the debug hook CCL_MC=1)
bool ring4(const RingGeo& g);
// GCL13 (DESIGN.md 2.109): the fused store-and-forward gather's 2-tile reader runs the row form on QB2's 4-die ring
// (XAG_ROW2; not the RS / probe / split gathers, not a 2D fabric, not the multicast gather, not a Galaxy group); debug
// hook CCL_ROW2=0 keeps the per-tile cursor form (A / B)
bool gather_row2(const RingGeo* ring, uint32_t tpp, bool mc);
// the neighbour of rank r in direction d (0 forward r + 1, 1 backward r - 1), none past a line's end
std::optional<uint32_t> nbr(const RingGeo& g, uint32_t r, uint32_t d);
// G block b = 1..n-1 of rank r: delivered by the direction(s) in dirs (bit 0 forward workers, bit 1 backward) in their
// received segment seg (ring: blocks in the order r - 1, r + 1, r - 2, r + 2, ..., the last (r + n / 2) a half from each
// side; line: the same order without the ranks past either end)
struct BlockSrc {
    uint32_t dirs = 0, seg = 0;
};
std::vector<BlockSrc> block_table(const RingGeo& g, uint32_t r);
// the slice in each G block of rank r (block 0: its own): its K order, by which the weight is permuted
std::vector<uint32_t> ring_order(const RingGeo& g, uint32_t r);
// one worker's segments per sub-block (xag_common.h XAG_GEN): sent (nss: A + forwards; 0 at a line's end) and received
// (nsr), the ring's half last segment, the receiver's G block of each sent segment and this die's source block of each
// forward segment (src[0] unused)
struct WorkerSeg {
    uint32_t nss = 0, nsr = 0;
    bool half = false;
    std::vector<uint32_t> dst, src;
};
WorkerSeg worker_seg(const RingGeo& g, uint32_t r, uint32_t d);
// GCL multicast gather (FusedAG on a general group: lines by price, GCL7; rings under CCL_MC=1): worker (r, d)'s multicast
// range for the first / second half of each sub-block's link packets (ring: n / 2 and n / 2 - 1 forward, the other way
// backward; line: the hops to the end), its ready range, and its sources (ranks by distance upstream; on a ring the
// farthest sends half)
struct McWorker {
    uint32_t ra = 0, rb = 0, rr = 0;
    std::vector<uint32_t> src;
    bool farhalf = false;
};
McWorker mc_worker(const RingGeo& g, uint32_t r, uint32_t d);
// GCL7 (DESIGN.md 2.83): which gathers FusedAG may run on group g, given x's tile bytes tb: {store-and-forward,
// multicast}. Multicast on a general group's line (a ring keeps store-and-forward: GCL-1, the multicast gather measured
// slower on the Galaxy ring's compute-bound shapes and not re-measured), 2- or 4-tile packets (an fp32 x's 1-tile
// packets: store-and-forward). price_ag prices both where both may run and FusedAG runs the cheaper. Debug hook CCL_MC
// (A / B only): 0 store-and-forward only, 1 multicast wherever the general gather runs (rings too).
// GCL13 (DESIGN.md 2.109): QB2's 4-die ring offers both too (priced; the multicast gather's packets cross a link once
// per hop with no worker re-read, the store-and-forward forwards half a slice per worker from DRAM); CCL_MC=1 also forces
// it on a Galaxy ring of 4
struct GatherKinds {
    bool sf = true, mc = false;
};
GatherKinds gather_kinds(const RingGeo& g, uint32_t tb);
// the fused programs' matmul grid: the full grid less its last row (QB2 11 x 9, Galaxy 12 x 9)
std::pair<uint32_t, uint32_t> mm_grid(const RingGeo* g);
uint32_t default_kbw(uint32_t Ktl, uint32_t cap = 12);
std::vector<uint32_t> divisors(uint32_t n, uint32_t cap = 40);  // _ccl._divisors

// worker cores
std::vector<Core> free_cores(std::pair<uint32_t, uint32_t> used, std::pair<uint32_t, uint32_t> full, uint32_t n);
std::optional<std::vector<Core>> distinct_row_cores(
    std::pair<uint32_t, uint32_t> used, std::pair<uint32_t, uint32_t> full, uint32_t n);
std::set<noc::Link> rx_door_links(const RingGeo& g, uint32_t r);

struct LoopCosts {  // choose_workers' snd_us / rd_us / ret_us (defaults: the decoupled RS's XRD_*)
    double snd_us = XRD_SND_US, rd_us = XRD_RD_ISSUE_US;
    std::array<double, 2> ret_us{XRD_RD_NOC0_US, XRD_RD_NOC1_US};
    static LoopCosts rs1() { return {XRS_SND_US, XRS_RD_US, XRS_RET_US}; }
    static LoopCosts ag() { return {XAG_SND_US, XAG_RD_US, XAG_RET_US}; }
    // GCL3: the gather's loops at tpp tiles per packet of tb bytes (ret_us[k]: the reader on NoC k's added commands:
    // the NoC1 split under the fabric bit, KRN; unpriced before GCL3)
    static LoopCosts ag(uint32_t tpp, uint32_t tb, uint32_t hdr_b = 0);  // GCL9: hdr_b = RingGeo::hdr_b
    int pkt_flits = noc::ETH_PKT_FLITS;  // GCL3: a packet's flits on the sender's NoC route (eth_stream_times)
    // GCL6 (DESIGN.md 2.80): the NoC1 write flits of one incoming packet's payload (the fabric router writes it to
    // the receiving die's DRAM through each bank's NoC1 door, acked, as fast as the neighbour sends); 0: not counted
    int rx_wr_flits = 0;
    // GCL8 (DESIGN.md 2.80): never choose senders whose routes are shared (PlaceRow::shared), on either NoC: the Galaxy
    // gather's M1 avoidance rule (fused_ag_loops sets it on a Galaxy group). A plan with no other placement gets
    // t_pair = +inf (not placeable); the debug hooks XRD_NOC / XRD_PLACE still force any placement
    bool no_shared = false;
    // GCL14 (DESIGN.md 2.109): also offer the mixed sender NoCs (PlaceRow::noc 2 + d: direction d's senders on NoC0, the
    // other direction's on NoC1) with the far slice split between the directions by their packet times (fsplit): the
    // fused store-and-forward gather on QB2's 4-die ring at 2 tiles per packet, full interleave (fused_ag_loops)
    bool xnoc = false;
    double mix_rd1_us = 0.0;  // GCL14: the mixed form's NoC1 row-form reader (XAG_MIX_RD1_CYC; 0: the counted form)
};
// GCL6 (DESIGN.md 2.80): the fused gather's loops for its placement (choose_workers): LoopCosts::ag, ranked by the
// packet time fused_of charges (the 2-tile reader's NoC1 split, gather_rd_us; NoC1 senders against the incoming payload
// writes) on QB2's 4-die ring; on any Galaxy group (either axis) GCL3's ranking, because Galaxy NoC1 senders hit X9's M1,
// which max-min does not price (GCL8, DESIGN.md 2.80; §4 GCL8-1). A property of the call's topology (ring), not of a die.
// Debug hook CCL_PLRD=1 / 0 forces either
LoopCosts fused_ag_loops(uint32_t tpp, uint32_t tb, const RingGeo* ring = nullptr);
struct PlaceRow {
    std::string place;  // "row" | "rows"
    int noc = 0;  // the senders' NoC; GCL14: 2 + d = mixed (direction d's senders on NoC0, the other's on NoC1)
    double t_pkt = 0, t_pair = 0, hook = 0;  // rounded to 4 places, as the Python table
    bool shared = false;
    std::vector<Core> cores;
    // GCL14 (DESIGN.md 2.109), mixed rows only: the forward chain's far-slice share / 256 (xag_common.h XAG_FSPLIT) and
    // each direction's packet time (us at the loops' clock); t_pair is then the busier direction's time per packet of
    // the even split's sequence (1.5 slices / L)
    uint32_t fsplit = 0;
    std::array<double, 2> td{0.0, 0.0};
};
struct Placement {
    std::vector<Core> cores;
    int noc = 1;
    double t_pair = 0;
    std::vector<PlaceRow> table;
    uint32_t fsplit = 0;                  // GCL14: PlaceRow::fsplit of the chosen row (0: the even split)
    std::array<double, 2> td{0.0, 0.0};   // GCL14: PlaceRow::td of the chosen row
};
// GCL14 (DESIGN.md 2.109): a mixed-NoC placement (PlaceRow::noc 2 / 3) and the direction whose senders use NoC0
inline bool place_mixed(int noc) { return noc >= 2; }
// GCL14: the packets of each direction's worker sequence (link 0, the busier) over the call under the far split fs / 256
// (0: the even split): row chunks ends (cumulative Mt), Ktl, sub-blocks per chunk (1, or the K blocks nkb), L, tpp
std::array<uint32_t, 2> xsplit_seq(
    const std::vector<uint32_t>& ends, uint32_t Ktl, uint32_t nsub, uint32_t L, uint32_t tpp, uint32_t fs);
// exclude: (place, noc) pairs never chosen (no debug hooks in the C++ op)
// f_ghz: the AICLK the Ethernet streams' link rates are taken at: F_MAX, or the pinned clock (CLK, DESIGN §2.47)
Placement choose_workers(
    const RingGeo& g, const cost::Geometry& geo, std::pair<uint32_t, uint32_t> used, uint32_t L, const LoopCosts& lc,
    const std::vector<std::pair<std::string, int>>& exclude = {}, double loop_us = XRD_LOOP_US,
    double f_ghz = clk::price_clock());

// the 2D plans of the fused programs (_ccl.plan_2d; the weight's epilogue in epi, cb_room None)
struct Plan2D {
    double t = 0;
    std::vector<cost2d::Chunk> chunks;
};
struct Plan2DArgs {
    std::pair<uint32_t, uint32_t> grid = GRID;
    std::vector<uint32_t> ibws;
    std::optional<uint32_t> ocb;
    uint32_t min_blocks = 1;
    std::optional<uint32_t> Nt;
    bool rem = true;
    uint32_t m_mult = 1;
    bool out_l1 = false;  // GCL2: an L1 interleaved output (the 2D writers' L1 pages)
    bool one_chunk = false;  // GCL3: the one-chunk plan only (CandKw::one_chunk)
    // GCL6 (DESIGN.md 2.80): transposed candidates too (CandKw::tr; FusedAG only: build_fused_ag puts the in0 senders
    // and the gather's gate cores in row 0 of a transposed grid)
    bool tr = false;
    bool tr_only = false;  // GCL6: transposed candidates only (CandKw::tr_only; none where tr is refused)
    // GCL13 (DESIGN.md 2.109): plan_2d_multi only: this args' plan is args alias_of's searches restricted to this args'
    // ibws (a subset of alias_of's), chosen by the same rule; no search of its own (-1: searched)
    int alias_of = -1;
};
std::optional<Plan2D> plan_2d(const WeightLayout& w, const cost::CostEpi& epi, uint32_t S, const Plan2DArgs& a);
// GCL8 (DESIGN.md 2.80): plan_2d for several args at once, every (args, ibw) search on its own thread (up to
// min(16, cores)); each result is plan_2d's for those args, bit for bit. alongside (optional) runs on the calling thread
// while the workers search
std::vector<std::optional<Plan2D>> plan_2d_multi(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t S, const std::vector<Plan2DArgs>& as,
    const std::function<void()>& alongside = {});
// _mm2d._cfg_out's rounded terms of a chunk (what the RS prices read)
struct RTerms {
    double t_us = 0, fill = 0, out_tail = 0;
};
RTerms rounded_terms(const cost2d::Chunk& c);

// prices
uint32_t gather_stream_packets(uint32_t Mt, uint32_t Ktl, uint32_t L, uint32_t tpp = 2);
std::vector<uint32_t> gate_arrivals(
    uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t rows0, uint32_t L, std::optional<uint32_t> segk = std::nullopt,
    uint32_t tpp = 2);
// GCL14 (DESIGN.md 2.109): gate_arrivals of the full interleave (ilv 2) under the far split fs / 256, per direction: each
// event's count on the forward (first) and the backward (second) worker's sequence that completes it (0: none)
std::vector<std::array<uint32_t, 2>> gate_arrivals_x(
    uint32_t Ktl, uint32_t kbw, uint32_t rows0, uint32_t L, std::optional<uint32_t> segk, uint32_t tpp, uint32_t fs);
double tt_rs_us(uint32_t S);
double split_us(double t_amm, uint32_t S);
std::pair<uint64_t, uint64_t> rs_phase_bytes(const WeightLayout& w, uint32_t Nb, uint32_t Mt, bool stash, uint32_t rs_reads = 3);
// X9: rs_phase_bytes split into ((read, write) of phase 0, (read, write) of the later phases)
std::pair<std::pair<uint64_t, uint64_t>, std::pair<uint64_t, uint64_t>> rs_phase_rw(
    const WeightLayout& w, uint32_t Nb, uint32_t Mt, bool stash, uint32_t rs_reads = 3);
bool stash_fits(const cost2d::Chunk& c, const WeightLayout& w);
double dram_bw();
// X9: us of rd read / wr write bytes of page-interleaved DRAM traffic at AICLK f (the writes held to their doors)
double dram_us(double rd, double wr, double f);
// X9: a plan_2d chunk re-priced at AICLK f (its cfg as _cfg_out leaves it: Nt_full dropped)
struct ChunkAt {
    double t_us = 0, fill = 0, tail = 0, busy = 0;
};
ChunkAt chunk_at(const WeightLayout& w, const cost::CostEpi& epi, const cost2d::Chunk& c, double f);
// X9: busy core-cycle equivalents a 4-phase RS program adds to its 4 quarter-N matmul phases
double rs_busy(const WeightLayout& w, uint32_t Mt, uint32_t Nbt, bool stash, int64_t dram_parts, int64_t noc_parts,
               int64_t restash = 3);

// the call's automatmul plan (the split paths' matmul: automatmul's own plan on the full grid, DRAM io); throws if none
using AmmPlan = std::function<cost::PlanC(uint32_t S)>;

struct AgPrice {
    double fused = INF, split = INF, amm_full = INF, amm_grid = INF, gather = 0, stall = 0, clk = 0;
    bool planned = false;  // a reduced-grid plan exists (else only fused / split / gather are set)
    // GCL3 (DESIGN.md 2.55): the fused path's 2D plan (the cheaper fused price of the matmul-cheapest plan and the
    // one-chunk plan) and its gather's tiles per packet; plan_fused_ag builds this plan
    std::optional<Plan2D> plan;
    uint32_t tpp = 2;
    bool mc = false;  // GCL7 (DESIGN.md 2.83): the fused path's gather is the multicast one
    // GCL12 (DESIGN.md 2.100): the store-and-forward gather's forwarding granularity where price_ag chose it (0: per K
    // block, 1: per chunk); -1: Spec's packet-count rule (SEGK_MIN_PKTS)
    int segk = -1;
    // GCL13 (DESIGN.md 2.109): the gather K block width the fused price was taken at (price_ag's kbw, or its choice
    // under kbw_free)
    uint32_t kbw = 0;
};
// ring nullptr: offline (T_PKT_US); else the FusedAG placement's packet time (choose_workers with the XAG_* loops).
// GCL13 (DESIGN.md 2.109): kbw_free (a weight read in place in its natural K order, whose layout does not depend on the
// gather's K blocks; on QB2's 4-die ring): the fused path's gather K block width is priced too, every even divisor of
// Ktl that the plan's in0 K block divides (the plan searched over every divisor of Ktl), the cheapest fused price (on
// a tie kbw)
AgPrice price_ag(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t S,
    const AmmPlan& amm, const RingGeo* ring = nullptr, const cost::Geometry* geo = nullptr, bool out_l1 = false,
    bool kbw_free = false);
std::string choose_ag(const AgPrice& p);

struct RsPhase {
    double t_ph = 0, dram0 = 0, dram = 0, r_rd = 0;
    bool stash = false;
};
struct RsPrice {
    double fused = INF, clk = 0, step = 0, xfer = 0, mm = 0;
    std::vector<RsPhase> phases;
};
// ring nullptr: offline (T_PKT_US); else each chunk's FusedRS1 placement (choose_workers with XRS_* loops). X9: at the
// call's AICLK (f forces one)
RsPrice price_rs(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo* ring, const cost::Geometry& geo,
    std::optional<double> t_pkt = std::nullopt, std::optional<double> f = std::nullopt);
struct RsdStage {
    double t_ph = 0, t_pkt = 0, end = 0, door = 0;
    uint32_t npk = 0;
};
struct RsdPrice {
    double fused = INF, clk = 0, mm = 0;
    std::vector<RsdStage> stages;
    std::vector<std::pair<std::optional<std::string>, int>> picks;  // per chunk (place, sender NoC)
    bool planned = false;
};
// X9: every choose_workers candidate priced as a whole call (the NoC1 readers' door term), the cheapest picked
RsdPrice price_rsd(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo* ring, const cost::Geometry& geo,
    std::optional<double> t_pkt = std::nullopt, std::optional<double> t_loc = std::nullopt,
    std::optional<double> f = std::nullopt, int noc = 0);
// X9: matmul + tt-metal's RS back to back at the matmul's AICLK (split_price)
struct SplitPrice {
    double split = INF, amm = 0;
    std::optional<double> clk;
};
SplitPrice split_price(const WeightLayout& w, uint32_t S, const AmmPlan& amm, const RingGeo* ring = nullptr);
// GCL: tt-metal's reduce_scatter_minimal_async run E on a Galaxy group (n, ring / line), measured behind a filler as
// X5's QB2 table, interpolated in the bytes per die (S N 2); nullopt where no table covers the group
std::optional<double> tt_rs_us_glx(uint32_t S, uint32_t N, uint32_t n, bool ring);
// {"split", "fused", "decoupled"} in that order (choose_rs: the first cheapest)
std::vector<std::pair<std::string, double>> rs_prices(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo,
    const AmmPlan& amm);
std::string choose_rs(const std::vector<std::pair<std::string, double>>& prices);
// GCL: whether a general group runs the fused RS paths (FusedRS1 / FusedRSD with n phases)
bool rs_gen_ok(const RingGeo& g);

// FusedRSD's chunk rows multiple (bank pairs); FusedRS step blocks / weight runs
uint32_t rsd_mult(uint32_t Nbt);
// step k = 1..n of rank r on a ring of n: the first half of block r - k (forward chain) and the second half of block
// r + k (backward chain); step n is the die's own block (GCL: n = 4 is X2's table)
std::pair<uint32_t, uint32_t> step_blocks(uint32_t r, uint32_t k, uint32_t n = N);
std::vector<std::pair<uint32_t, uint32_t>> step_runs(
    uint32_t r, uint32_t k, uint32_t Nbt, uint32_t nt0 = 0, std::optional<uint32_t> Nt = std::nullopt, uint32_t n = N);
std::vector<std::pair<uint32_t, uint32_t>> rsd_runs(uint32_t r, uint32_t k, uint32_t Nbt, uint32_t n = N);

// The epilogue the fused programs run with: act_variant(act_key(act), "bf16"), bf16 output.
// GCL2: the activation (gathered) dtype, the output dtype and a fused bias (2D epilogue); defaults: X8's bf16 call
cost::CostEpi ccl_epi(const std::optional<std::string>& act, Dt idt = Dt::BF16, Dt odt = Dt::BF16, bool bias = false,
                      Dt bdt = Dt::BF16);

}  // namespace ttnn::experimental::prim::automatmul::ccl
