// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The _cost2d helpers the 1D price (_mode1d, cost1d.cpp) calls as C2.<name>: defined in cost2d.cpp, unchanged
// (C2.C at its defaults, AMM_2D_NOC on). Internal to the cost models. Each definition in cost2d.cpp carries its
// mechanism and source; units are AICLK cycles unless the name ends in _us (us at the AICLK f in GHz).

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ttnn::experimental::prim::automatmul::cost2d::internal {

// NAT26 (DESIGN.md 2.99.5): the call's activation bytes per 32-row tile, for the one-column subblock's re-unpack in
// pair_cycles (thread-local: set by Planner::plan and cost2d::plan, carried to par_for's workers; 0 = unknown: the
// MB-1a table as before)
inline thread_local uint32_t t_atb = 0;
struct AtbScope {
    uint32_t old;
    explicit AtbScope(uint32_t atb) : old(t_atb) { t_atb = atb; }
    ~AtbScope() { t_atb = old; }
    AtbScope(const AtbScope&) = delete;
    AtbScope& operator=(const AtbScope&) = delete;
};
double reload_cycles(int64_t tiles, bool dst16 = false);  // ISR-7 dst16: bf16 partials
// fixed cycles per K block by subblock size (nb > 2: FASTBLK; power: the TDP activity's cycles)
double c_blk(int64_t tiles_per_sub, int64_t nb, bool power);
int phases(const std::string& fid);  // _cost2d.PHASES
// NAT14: MVMUL cycles per tile pair by the in0 tile's rows: 16 x phases (32 rows), 8 x phases (th 8 / 16, the 16x32 class)
int mv_pair_cycles(const std::string& fid, uint32_t th, int64_t tw = 32);
// mmb (NWT R2): the compute runs matmul_block (transposed in1 tiles), not the row loop: its per-call cost
// th (NAT7): the activation tile's rows; below 32 (tt-metal's tiny tiles) matmul_block on th-row tiles,
// hw::mm_pair_cycles(th, ...) (the BANDS / sparse tiny-tile pair: the weight unpack or the th / 8 MVMUL row groups)
double pair_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                   int64_t kdepth, bool mmb = false, uint32_t th = 32, int64_t tw = 32);  // NAT8: tw, the weight tile's width
// CMO (DESIGN.md 2.32): the pack thread per subblock, the subblock period max(math, pack), per pair, and the 1D
// partials handshake's exposed pops per block
double pack_sub_cycles(int64_t tiles, bool dst16);
double sub_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb, int64_t kdepth,
                  bool dst16, bool mmb = false, uint32_t th = 32, int64_t tw = 32);
// FIT4 (DESIGN.md 2.48, FIT2-2): a K block's compute: max(math chain, unpack chain + the per-block fixed work) where the
// math binds and on (debug hooks 2D_BLKMAX / 1D_BLKMAX = 1), else pairs x cyc + fixed
double blk_compute_cycles(const std::string& dtype, int64_t pairs, double cyc, int64_t sh, int64_t sw, const std::string& fid,
                          uint32_t w_tb, int64_t kdepth, bool dst16, bool mmb, double fixed, bool on,
                          uint32_t th = 32, int64_t tw = 32);  // (NAT7: th, the tiny tiles' pair and pack, as eff_pair_cycles)
double eff_pair_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                       int64_t kdepth, bool dst16, bool mmb = false, uint32_t th = 32, int64_t tw = 32);
double handshake_cycles(const std::string& dtype, int64_t sh, int64_t sw, const std::string& fid, uint32_t w_tb,
                        int64_t kdepth, int64_t nsub, bool dst16, bool mmb = false, int64_t tw = 32);
// cycles per subblock of st pages from the writer tables (MEAS_dm s1); col "max" | "n0" | "n1"
double writer_cycles(const std::string& mem, double st, const std::string& col, int64_t writers);
double mcast_us(double nbytes, int64_t dests, double hops, double f, double extra);
double flag_us(double hops, double f);
double in1_req_us(double f, double in0_gbps, double atb = 2048);  // atb: activation bytes per page
double in0_bank_balance(int64_t Mt, int64_t Kt, int64_t ibw, int64_t nb);
// [(c0, width, bank)] in column order
std::vector<std::array<int64_t, 3>> strip_segments(int64_t Nt_full);
std::string tb_name(uint32_t w_tb);

}  // namespace ttnn::experimental::prim::automatmul::cost2d::internal
