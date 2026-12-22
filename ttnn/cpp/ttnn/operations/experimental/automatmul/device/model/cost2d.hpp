// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// First-principles time model of the 2D multicast program (port of _cost2d.py: simulate, estimate, lower_bound,
// candidates, choose, plan / _plan) and _mm2d.plan_2d's entry. The block-by-block max-plus recursion with the in0 /
// in1 sender loops (read-ahead, early in1 issue, prefetch split), compute, the output writers, the steady-state jump,
// the in0 duty fixed point and the AICLK fixed point. Constants are _cost2d.C at their defaults with AMM_2D_NOC on
// (mechanism-derived multicast / issue terms from _noc); pricing options that program_2d does not build (in0_pos east,
// in0_n 2, first_split, in1_place, in0_order mc_first, the split writer) are not ported.
//
// Reading guide (details: the header comment of cost2d.cpp; DESIGN §2.4, §2.18, §2.32, §2.36-§2.39):
// - estimate() is the price of one configuration. By default it is the closed form of DESIGN §2.37 (P6), not the
//   block recursion: per-block terms (blk_pre / blk_at in cost2d.cpp), the steady period lam as the max over the
//   program's loops, then the span as max-plus over the chains, plus the output writer's tail. simulate() (the block
//   recursion) is only reached with debug hook 2D_SIM=1.
// - Units: per-block terms and the span are in us at a given AICLK f (GHz); cycle constants are AICLK cycles and are
//   turned into us by / (f 1e3). The price is in us.
// - The clock: f solves f = clk::clock(dtype, fid, busy / (T(f) 1e3)) (clock.hpp, DESIGN §1.8, §2.10), busy = the
//   kernel's busy core-cycles x DUTY_K x in0_k + k_dram_b x DRAM bytes + k_noc_b x NoC-only bytes (§2.72).
// - lower_bound() / the grid bounds feed choose()'s branch and bound (DESIGN §2.0, §2.38): every bound term is
//   a + b / f with a, b >= 0, so a bound at F_MAX holds at any clock.

#pragma once

#include "dispatch.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::cost2d {

// one program_2d configuration (the cfg dict of _cost2d.candidates, plus bounded_candidates' Nt_full / nt0)
struct Cfg {
    uint32_t grid_x = 1, grid_y = 1;  // cfg["grid"]
    uint32_t pcm = 1, pcn = 1, ibw = 1, sh = 1, sw = 1;
    bool pad = false, read_ahead = false, in0_amm = false;
    uint32_t Mt = 0, Nt = 0, budget = 1400 * 1024, cores = 1;
    bool l1acc = false;
    std::optional<double> oscale;   // epilogue keys, present only when not the default
    std::optional<uint32_t> ocb;
    uint32_t rem = 0;
    bool tr = false;
    uint32_t nob = 1, nobw = 1;  // output blocks per core along M / N
    uint32_t Nt_full = 0, nt0 = 0;
    // ISR-7: a DRAM output priced on its routes (cfg out_px / out_perm): the die's physical column of each logical
    // grid column (empty: the writer table) and the in-place interleaved weight's output column permutation
    std::vector<int> out_px;
    uint32_t out_perm = 0;
    bool dst16 = false;  // ISR-7: a caller's bf16 Dst (cfg "dst16": the bf16-Dst contour, clk::clock dst16)
    double osc() const { return oscale.value_or(1.0); }
    uint32_t ocbv() const { return ocb.value_or(2048); }
    std::optional<uint32_t> atb;  // activation bytes per tile (NAT: bf8 / bf4 / fp32 in0), present only when not 2048
    uint32_t atbv() const { return atb.value_or(2048); }
    bool bias = false;  // NAT: a fused bias (the bias / scratch CBs, the last block's bias pass)
    bool il = false;    // NAT: the weight read tile by tile through its TensorAccessor (WeightLayout::il)
    bool trb = false;   // NAT: stored [N, K] (the read's bank map)
    uint32_t bias_tb = 2048;
    uint32_t l1b = 0;   // NAT-4: the weight in L1: the L1 banks its pages rotate over (0: DRAM; WeightLayout::l1_banks)
    uint32_t l1shr = 0, l1shc = 0;  // NAT-4: an L1-sharded weight's shard in tiles (0: interleaved)
    bool tra = false;   // NAT-4: transpose_a: the in0 tiles transposed in compute before the matmul (tt sender only)
    bool rm = false;    // NAT12b: a row-major output (the untilize pass after the K loop, row-page writes)
    // NAT20: a row-major output's writer column map: the in-place weight's AMM_OUT_PERM_WB (0: natural columns). Each
    // tile of a core's block is then its own output column run (one request per tile and datum row)
    uint32_t rm_wb = 0;
    bool mmb = false;   // NWT R2: transposed-tile storage: matmul_block priced (no row loop)
    uint32_t th = 32;   // NAT7: the activation / output tile's rows (8 / 16: tt-metal's tiny tiles; matmul_block)
    uint32_t bl1 = 0;         // NWT-3: the batched mode's L1 variant flags (mm2d_program.hpp BL1_*)
    bool sp_res = false;      // SPM: sparse_matmul's resident activation (AutomatmulSparse::res)
    uint32_t sp_s1 = 0;       // SPM2: sparse_matmul's weight read-ahead slots (AutomatmulSparse::in1_slots)
    bool sp_mc = false;       // SPM2: sparse_matmul's activation multicast (AutomatmulSparse::mc)
    uint32_t sp_vc = 0;       // SPM4: sparse_matmul's weight read VCs: 0 VC 1, 1 bank & 3, 2 crossing-free (AutomatmulSparse::vc)
    bool sp_frd = false;      // SPM4: sparse_matmul's grouped stateful weight reads (AutomatmulSparse::frd)
    // R2D (DESIGN 2.49): an in-place interleaved weight read in natural column order (il read, out_perm 0); planned
    // only behind 2D_NATW for an L1-sharded output (Planner::plan2d_kw), carried to Automatmul2DChunk::natw
    bool natw = false;
    uint32_t bq = 0, bg = 1;  // NAT round 3: the batched mode (bq batches per core, bg batch groups; 0: not batched)  // NAT: the fused bias's tile bytes (its dtype)
    // NAT8 (DESIGN §2.73): the weight's (and output's) tile width: 32, or 16 (32x16 weight tiles: the in1 32x16 MOP's
    // 8 MVMULs and half the SrcA datums per pair, [32, 16] output and partials tiles)
    uint32_t tw = 32;
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul (0 none; 1 b [M, N]; 2 b one row [1, N]): its operands' CBs, the in0
    // RISCs' reads (each core's a block and b block / row, in pieces after K blocks 0 .. nb - 2) and the last block's
    // pass; ta_tb / tbb the operands' tile bytes; tern_s1: s = 1 (no SFPU multiply)
    uint32_t tern = 0, ta_tb = 2048, tbb = 2048;
    bool tern_s1 = true;
    // the operands' CB bytes (a's block, b's block or row, the scratch unless the bias pass has one)
    // NAT22-2 (DESIGN.md 2.99): a row-major output's CB 4 subblock row (sh x the sw-padded pcn tiles) beside CB_RM
    double rm_cb() const { return rm ? double(sh * ((pcn + sw - 1) / sw) * sw) * double(ocbv()) : 0.0; }
    double tern_cb() const {
        return tern ? double(pcm * pcn) * ta_tb + double(tern == 2 ? pcn : pcm * pcn) * tbb + (bias ? 0.0 : double(sh * sw) * 4096)
                    : 0.0;
    }
};

// The price's reported terms (us unless noted): f the solved AICLK (GHz); rho the in0 rows' read duty (IN0_CONC);
// fill block 0's critical path; compute nbt x t_blk; exp_in0 / exp_in1 compute's waits on the in0 / in1 chains;
// out_tail span - the last compute end; busy the TDP activity (busy core-cycles); period the steady period lam.
struct Terms {
    double f = 0, rho = 0, fill = 0, compute = 0, exp_in0 = 0, exp_in1 = 0, out_tail = 0, busy = 0, period = 0;
    uint32_t cores = 0, nb = 0, nslot0 = 0, nslot1 = 0, nob = 1;
    dispatch::Terms disp;  // TRC: reported (estimate fills it at the solved clock), not in the price
};

struct Io {
    bool din = true, dout = true;  // input / output in DRAM (_cost2d._io)
    // NAT: an L1-sharded input read in place (the tt in0 sender's TensorAccessor): its shard's tile rows / columns
    // (0: interleaved). The in0 senders whose rows lie in one shard read its pages from that one core: their responses
    // share its NoC port (LINK_B_CLK per cycle), split over the shard columns a K block spans (in0_shard_cap).
    uint32_t in_mh = 0, in_kw = 0;
    // PRVB2 (DESIGN §2.45): an L1-sharded output's shard geometry (out_sg_pack; 0: interleaved or unknown), for its
    // routed writes (out_l1_link_cycles, debug hook 2D_OWL1)
    uint64_t out_sg = 0;
    // KRN (DESIGN.md 2.41): a DRAM output written posted, completed by each writer's fence (the program's default);
    // false: acked writes (the collectives' programs, whose XRS signals wait for the acks)
    bool posted = true;
    // R2D2 (DESIGN §2.56, R2D-1): an L1-sharded input's shard grid (out_sg_pack of [in_mh, in_kw], its grid width and
    // orientation; 0: interleaved or unknown), for the tt in0 senders' routed shard reads (in0_l1_link_cycles)
    uint64_t in_sg = 0;
};
// PRVB2: pack an L1-sharded output's shard [mh, nw] tiles, the shard grid's width gw (cores per row of the bounding box
// from (0, 0)) and its orientation (cm: shard (rb, cb) on core (rb, cb); else shard s = rb x ncb + cb on core
// (s mod gw, s / gw), ROW_MAJOR)
inline uint64_t out_sg_pack(uint32_t mh, uint32_t nw, uint32_t gw, bool cm) {
    return (mh && nw && gw && mh < 65536 && nw < 65536 && gw < 256)
               ? uint64_t(mh) | uint64_t(nw) << 16 | uint64_t(gw) << 32 | uint64_t(cm) << 40 | uint64_t(1) << 41
               : 0;
}

// candidate filters and output pricing (_mm2d._cand_kw + AutoMatmulWeight.epi_kw)
struct CandKw {
    bool pair = false;
    double oscale = 1.0;
    uint32_t ocb = 2048;
    uint32_t atb = 2048;  // activation bytes per tile (hw::dt_tile_bytes(idt, 32))
    bool rem = true, tr = false, tr_only = false;
    uint32_t nob = 1, nob_min = 1, nobw = 1;
    uint32_t ibw_only = 0;  // candidates' ibw_only (0: None): only this K block (also above the cap)
    bool amm_only = false;  // candidates' in0s=("amm",) (_ccl.plan_2d: the fused programs extend automatmul's sender)
    std::vector<int> out_px;  // ISR-7 (_cost2d.OUT_KW): set on every candidate (Cfg::out_px / out_perm / dst16)
    uint32_t out_perm = 0;
    bool dst16 = false;
    bool tt_only = false;   // in0s=("tt",) (NAT: an L1-sharded input is read through the tt sender's TensorAccessor)
    bool bias = false;      // NAT: a fused bias (C++ only)
    bool il = false;        // NAT: WeightLayout::il (C++ only): one-tile requests over the 8 banks, no read-ahead
    bool trb = false;       // NAT: WeightLayout::trb: matmul_block (no row loop): whole subblocks only
    bool mmb = false;       // NWT R2: WeightLayout::ttr: whole subblocks, matmul_block priced
    uint32_t bias_tb = 2048;  // NAT: the fused bias's tile bytes (its dtype)
    uint32_t bpb = 0;         // NAT-14: WeightLayout::bpb (a batched weight height-sharded by batch over the banks)
    uint32_t l1b = 0;         // NAT-4: WeightLayout::l1_banks (an L1 weight)
    uint32_t l1bps = 0;       // NWT-3: WeightLayout::l1_bps (an L1 weight sharded by whole batches, one shard column)
    const std::vector<uint16_t>* l1_bank_core = nullptr;  // NWT-3: WeightLayout::l1_bank_core (L1 bank map)
    const std::vector<int>* phys_x = nullptr;              // NWT-3: WeightLayout::phys_x (logical x -> NoC x)
    uint32_t gx = 0;                                       // NWT-3: the grid's columns (logical core index y gx + x)
    // PV: WeightLayout::l1_shard_cores (INPLACE runs on them: their positions for the link loads)
    const std::vector<std::pair<uint32_t, uint32_t>>* l1_cores = nullptr;
    bool l1wil = false;  // PV: WeightLayout::l1_il (the weight's own pages on l1_bank_core; else sharded: not routed)
    uint32_t l1shr = 0, l1shc = 0;  // NAT-4: WeightLayout::l1_shr / l1_shc
    bool tra = false;         // NAT-4: transpose_a (C++ only)
    bool rm = false;          // NAT12b: a row-major output (row-page writes priced; no NOB / remainder subblocks)
    uint32_t th = 32;         // NAT7: tiny activation tiles (atb / ocb / oscale already th-row; mmb set)
    // GCL3 (DESIGN.md 2.55): one chunk only (no M / N chunking, no uneven split): the fused all-gather prices a
    // one-program plan against the chunked one (a later chunk's program starts only after the whole gather)
    bool one_chunk = false;
    uint32_t tw = 32;  // NAT8: WeightLayout::tw (Cfg::tw)
    // GCL5 (C9): the fused addcmul (Cfg::tern): automatmul's in0 sender, one output block per core
    uint32_t tern = 0, ta_tb = 2048, tbb = 2048;
    bool tern_s1 = true;
    // GCL4 (C8): output chunks of ochunk tiles (tt-metal's chunks): one output block per core no wider than a chunk
    // (its writes then reach at most two chunks, amm_och.h), one N part (0: none)
    uint32_t ochunk = 0;
    // GCL4 (two-tensor input, CostEpi::kspl): the activation's K prefix is kspl tiles wide: automatmul's in0 sender
    // only (AMM_IN0_KSPL), and only K blocks that lie inside one tensor (ibw divides kspl); priced as any call (0: none)
    uint32_t kspl = 0;
};
// ISR-7 (_cost2d.out_write_pages): pages of the busiest link or DRAM door of one 2D program's DRAM output writes
int64_t out_write_pages(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x);
// ISR-7d (_cost2d.out_write_loads / out_write_cycles): the busiest door's pages and every link's (eject, pass-through)
// pages; the write phase's pacing cycles = max(door x WR_DOOR_CYC, max over links of eject x WR_DOOR_CYC + pass x
// WR_FLIT_CYC)
const std::pair<int64_t, std::vector<std::pair<int64_t, int64_t>>>& out_write_loads(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x);
// PRVB2 (DESIGN §2.45): an L1-sharded output's writes on their routes: the busiest link or ejection port in flits (one a
// cycle) over every output page from its writer to its shard core (in place: out_perm's column map), cycles
double out_l1_link_cycles(uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out,
                          uint32_t perm, const std::vector<int>& phys_x, uint64_t out_sg, double page_bytes);
// R2D2 (DESIGN §2.56, R2D-1): the tt in0 senders' reads of an L1-sharded input on their routes, per K block: the
// busiest link or port in flits (one a cycle) over every sender's pages of that block from its shard cores. first:
// block 0, second: the largest over the later blocks (cycles; 0: no known shard grid)
std::pair<double, double> in0_l1_link_cycles(uint32_t Mt, uint32_t Kt, uint32_t pcm, uint32_t ibw, bool tr,
                                             const std::vector<int>& phys_x, uint64_t in_sg, double page_bytes);
double out_write_cycles(
    uint32_t Mt, uint32_t Nt, uint32_t pcm, uint32_t pcn, bool tr, uint32_t nt0, uint32_t Nt_out, uint32_t perm,
    const std::vector<int>& phys_x, double page_bytes);  // PWR: pages of page_bytes (noc::wr_door_cyc / wr_flits)
// NAT-4: transpose_a's in0 transpose pass in mm2d_compute (tt-metal's transpose_tile_block): cycles for n in0 tiles
double tra_pass_cycles(double n);
// NAT20 (DESIGN.md 2.82 "Price"): a row-major output's mechanisms, AICLK cycles, one set for every family (1D / 2D
// mm2d_compute + amm_rm::block, BANDS / ROWS compute.cpp + astream_out) and for ttnn's to_layout on the tiled route.
// The untilize (amm_rm::untilize_rows) runs on the compute pipeline: per call (reconfig, init, uninit) RM_U_CALL, per
// tile RM_U_TILE (fast untilize, bf16, W >= 2, contiguous tile rows) or RM_U_TILE_COPY (copy_tile + pack_untilize_dest);
// in mm2d_compute the matmul's configuration back after it, RM_U_REINIT [M: Galaxy 296146 zones C_RMR (T1): BANDS W 4 /
// 12 / 30 one tile row per call 1622 / 2845 / 5544 (slope 152 / tile, intercept 1014); 1D W 2 per subblock row 1366 (=
// 1014 + 48 + 2 x 152); copy path 174 / tile (NAT19)].
inline constexpr double RM_U_CALL = 1014.0, RM_U_REINIT = 48.0, RM_U_TILE = 152.0, RM_U_TILE_COPY = 174.0;
// one untilize_rows call over rows tile rows of W tiles (fast: the fast untilize applies; mm: inside mm2d_compute)
double rm_untilize_cycles(int64_t W, int64_t rows, bool fast, bool mm);
// the writer's issue for one tile row (amm_rm::block): per bank its door state (noc_async_write_set_state: address and
// VC, a page write's issue C_WPG) and per datum row and column run one stateful request (C_ISS1_REQ, the strip reader's
// stateful per-request issue) [K: DM s10B zones]
double rm_row_issue_cycles(int64_t runs);
// One DRAM door's time per row-segment write of seg_bytes (posted, one packet): the door's write ingest as every
// output's (noc::wr_door_cyc: the held N14 form, or the WRDOOR probe's per packet + per flit with debug hook WRDOOR=1)
// plus GDDR1's row-locality wait (door_loc_cyc: noc::gddr::rows_locality_cycles, the reopened-bank wait by the DRAM
// rows the in-flight writes span, DESIGN 2.85; regions: 2D one per block row, BANDS / 1D 1, ROWS one per core; 0.2-1
// cycles per 768 B write at the 2D cells' 10-32 rows)
double rm_door_seg_cycles(double seg_bytes, int64_t regions, double f);
double door_loc_cyc(double req_bytes, int64_t regions, bool write, double f);
// The busiest door's time for rows datum rows of an output Nt tiles wide written as row segments by column blocks of
// pcn tiles (nbx = ceil(Nt / pcn) segments per row, the last one narrower; perm: Nt one-tile requests), ob bytes per
// datum, the rows over the eight
// banks round robin (row d in bank d % 8): ceil(rows / 8) rows' segments
// perm: the writer's AMM_OUT_PERM_WB column map: every tile its own run (Nt requests of 32 datums per row)
// NAT27: bank = false leaves out the busiest-GDDR-bank term (NoC0 row writers)
double rm_door_rows_cycles(int64_t rows, int64_t Nt, int64_t pcn, double ob, int64_t regions, double f, bool perm,
                           bool bank = true);
// NAT21 (DESIGN.md 2.82 "Price"): a request's share of the busiest GDDR bank, ns, when the writing regions' first tile
// rows are in flight together (2D: one per block row; 1D 1): each datum row's page (one row of a bank pair per 8 KB)
// split in its segments (perm: one per tile; else per column block), counted per GDDR bank (noc::gddr::touched). A bank
// holding two or more rows serves each of its requests in a full row cycle (noc::gddr::t_conf_ns: ACT, write, recovery,
// precharge); a bank with one row only its bursts. The largest of the busiest such bank's total and the channel's
// bursts, over the requests. Measured: Galaxy 296287 dt_up (11 regions, 64 B) 4.02 ns a request a door (3.26 AICLK
// cycles at ~0.81 GHz, saturated 32 k cycles) against 3.68 here; 296146 m2048's chunk (10 regions) 4.35 against 4.05:
// the busiest bank's share sets the ratio (1.08 measured, 1.10 here); il_head (1 region: one row per bank) writes its
// 7760 requests a door within the tiled tail + 3.4 us (bursts only)
double rm_bank_conflict_ns(int64_t rows, int64_t Nt, int64_t pcn, double ob, int64_t regions, bool perm);
// the column runs one datum row of a core's W-tile block splits into (amm_rm::block): W under the column map, else 1
inline int64_t rm_runs(int64_t W, uint32_t wb) { return wb > 1 ? W : 1; }

// NAT28 ILS (DESIGN.md 2.112): the 2D natural-order DRAM weight read (item 76's il loop: il, not [N, K], DRAM, one
// output block per core, automatmul's in0 sender, no fabric bit, no fused addcmul, posted or L1 output, pcn >= 2) split
// by block columns between the in1 sender core's two RISCs: RISCV_0 (the in1 sender, its NoC) reads columns [0, r) of
// each K block, RISCV_1 (the in0 receiver, on the other NoC; on the corner core the in0 sender, after its own in0
// block's issue) columns [r, pcn), into the same CB slot (ILNOC1's handshake). r on the receiver cores, c on the corner:
// the closed-form balance of the two RISCs' issue chains (C_ISS1_BLK + requests x c_iss("in0_tt"); the corner's RISCV_1
// first issues its in0 block, C_ISS0_BLK + pcm ibw C_ISS0_PG). chain: the split read's issue chain per K block, its
// slowest RISC (cycles); chain1: the same for block 0's first ibw / 2 rows, which RISCV_0 multicasts ahead (unlinked)
// while the rest land; share: the largest share of a block's bytes one NoC carries (a reader's, or all readers'); x1:
// the corner's RISCV_1 in1 issue per K block (cycles, on the in0 sender's chain). The program (mm2d_program.cpp) and
// the price take r / c from here. Debug hook 2D_ILS=0: off (the head's read and price exactly).
struct IlsCols {
    uint32_t r = 0, c = 0;
    double chain = 0.0, chain1 = 0.0, share = 1.0, x1 = 0.0;
};
bool ils_enabled();
IlsCols ils_cols(uint32_t pcn, uint32_t ibw, uint32_t pcm, uint32_t nbx);

std::vector<Cfg> candidates(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& fid, uint32_t w_tb, std::pair<uint32_t, uint32_t> grid,
    uint32_t budget, const CandKw& kw);
std::pair<double, Terms> simulate(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, uint32_t w_tb, const std::string& fid, const Cfg& cfg, Io io, double f,
    const std::string& dtype, double rho, double act_cyc);
// f_at (X9): price at this AICLK instead of the program's own clock fixed point
std::pair<double, Terms> estimate(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& dtype, const std::string& fid, const Cfg& cfg, Io io,
    uint32_t w_tb, double f_lo, double act_cyc, std::optional<double> f_at = std::nullopt);
// TRC: (config destination rectangles, kernel-group rectangles) of program_2d and its dispatch terms at AICLK f
std::pair<int64_t, int64_t> dispatch_rects_2d(uint32_t Mt, uint32_t Nt, const Cfg& cfg);
dispatch::Terms dispatch_terms_2d(uint32_t Mt, uint32_t Nt, const Cfg& cfg, double f, int64_t calls = 10);
// busy core-cycle equivalents per DRAM / NoC-only byte (clk::k_dram_b / k_noc_b, DESIGN §2.72): the TDP activity
// of data movement. Measured: MEAS_cp s3 (-1.2 % AICLK per 100 GB/s of DRAM reads), DESIGN §1.8.
double dram_cyc_per_b();
double noc_cyc_per_b();
// clocked=false: the bound at F_MAX; with_clock: also the clock at the bound's activity (DESIGN §2.0, §2.38)
std::pair<double, double> lower_bound(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& fid, const Cfg& cfg, Io io, uint32_t w_tb,
    const std::string& dtype, bool clocked = true);
// a program's period from its span (us): max(launch floor, span + per-op overhead), both affine in the core count
// (FLOOR_A / FLOOR_B, OVH_A / OVH_B; measured MEAS_dm s6, DESIGN §1.10)
double period(double span, uint32_t cores, double f);
double launch_floor(uint32_t cores, double f);
// NAT: one subblock's fused-bias pass in mm2d_compute (2D and 1D), cycles [A: BANDS copy-out constants; DESIGN §2.24]
double bias_sub_cycles(double tiles);
// GCL5 (C9): one subblock's fused-addcmul pass in mm2d_compute (scratch pack, x b, x s, + a), cycles
double tern_sub_cycles(double tiles, bool scalar);

struct Choice {
    double t = 0;
    Cfg cfg;
    Terms terms;
};
std::optional<Choice> choose(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, uint32_t Nt_full, uint32_t nt0,
    std::optional<double> bound, double act_cyc, const CandKw& kw);

struct Chunk {
    Cfg cfg;
    uint32_t mt0 = 0, nt0 = 0, Mt = 0, Nt = 0;
    double t_us = 0;
    Terms terms;
};
// NAT round 3: the batched mode's plan for a weight [B, K, N] (every core its own in0 / in1 sender; C++ only)
std::optional<std::pair<double, Chunk>> plan_batched(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, uint32_t B, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw);
// NWT R1: sparse_matmul's item space (DESIGN §2.43 R1). items: T (b-sparse: in0 batches x E; a-sparse / both: the
// mask's entries; indexed: k); nnz: the active items when the caller gives ttnn's nnz (0: unknown, priced at T, an upper
// bound); zero_fill: an expanded output (inactive slots written as zeros); mask_pages / page_bytes: the mask's (or the
// index row's) ROW_MAJOR pages.
struct SparseShape {
    uint32_t items = 0, nnz = 0, mask_pages = 1, page_bytes = 0;
    bool zero_fill = false;
    bool indexed = false;  // SPM: the index row (every item active)
    bool mask_l1 = false;  // SPM: the mask / index row in L1
    uint32_t in0_rows = 0;  // SPM: the activation row blocks the items share (b-sparse: a's batches; 0: none shared)
    uint32_t th = 32;         // SPM2: the activation's (and the output's) tile height (Mt counts th-row tiles)
    double out_share = 0.125;  // SPM2: the output pages' share on the busiest DRAM bank (1 / 8: interleaved)
};
std::optional<std::pair<double, Chunk>> plan_sparse(
    uint32_t Mt, uint32_t Kt, uint32_t Nt, const SparseShape& sp, const std::string& dtype, const std::string& fid,
    Io io, std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, double act_cyc, const CandKw& kw);
// _cost2d.plan (and _mm2d.plan_2d's call): -> (t_us, chunks) or nullopt
std::optional<std::pair<double, std::vector<Chunk>>> plan(
    uint32_t K, uint32_t N, uint32_t M, const std::string& dtype, const std::string& fid, Io io,
    std::pair<uint32_t, uint32_t> grid, uint32_t budget, uint32_t w_tb, std::optional<double> bound, double act_cyc,
    uint32_t m_mult, CandKw kw);

}  // namespace ttnn::experimental::prim::automatmul::cost2d
