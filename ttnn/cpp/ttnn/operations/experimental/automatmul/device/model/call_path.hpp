// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The call path's decisions (port of automatmul._matmul / _cb_room, _l1s.matmul's GATHER-or-convert choice and
// _mlp.mlp_price): device-free given the CB room (cb_room_from_allocator reads it from a device).
// It decides the route (interleaved planner, L1S gather or conversion, MLP chain) and the CB room the planner
// (planner.hpp) plans in. Its own prices are the terms around the planner's: conversion_us (a ttnn conversion op,
// measured) and bias_add_us (assumed [A]: the add at the conversion rate). DESIGN §2.1, §2.7, §2.22, §2.24.

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "planner.hpp"
#include "../amm_hw.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::experimental::prim::automatmul::cost {

inline constexpr uint32_t CB_ROOM_STEP = 16 * 1024;

// what the caller's L1 tensors leave for CBs (_hw.l1_cb_room): the lowest allocated L1 address (else the bank size)
// less extra_per_bank, rounded down to CB_ROOM_STEP
uint32_t cb_room_from_allocator(tt::tt_metal::distributed::MeshDevice* device, uint32_t extra_per_bank = 0);
// _cb_room's rule on a measured room: nullopt when it is at least both full budgets
std::optional<uint32_t> call_cb_room(uint32_t room);

struct CallPlan {
    PlanC plan;
    bool half32 = false;  // the 16-row view of a 32-row input (faces 0-1), its rows 16-31 written as zeros
    // NAT13: a row-major output (epi.rm) served by the tiled plan and ttnn's to_layout after it (priced cheaper than
    // the native 1D / 2D row-major plan, rm_after_us): the caller converts
    bool rm_tiled = false;
    // NAT13 (DESIGN.md "Native epilogue: two routes"): a math-thread (UNARY) activation run after the call by one
    // ttnn.unary_chain over the whole grid, priced cheaper (unary_after_us) than the best plan with it fused (its SFPU
    // cycles on the plan's own output cores): the plan runs without it and the caller applies it
    bool act_after = false;
};
// automatmul._matmul's planning on an interleaved call: the plan for the input's tile height, and at M <= 16 with
// 32-row tiles also the 16-row view (half32), the cheaper one
CallPlan plan_call(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1);
// one planning walk for the call's epilogue as given (plan_call adds the routes around it); bound (NAT19): the walk's
// branch and bound starts there (Planner::bound0), so only a plan priced below it is exact; nothing below it throws
CallPlan plan_call_one(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th,
    const Force& force, bool in_l1, bool out_l1, std::optional<double> bound = std::nullopt);

// _l1s.matmul's choice for a sharded input and / or output: GATHER (BANDS reading the shards) with (P, cs, ks) and the
// variant from the L1-input BANDS estimate, or the interleaved path on converted tensors (fallback)
struct L1sChoice {
    bool gather = false;
    uint32_t P = 1, cs = 1, ks = 1;
    BandsVariant variant;
    std::optional<uint32_t> s_force;   // plan="gather:S=n": activation senders per band
    std::optional<PlanC> interleaved;  // the 2D plan (native2d) or the conversion route's interleaved plan
    // NAT: interleaved is a 2D plan run on the sharded tensors as they are (the tt in0 sender's / the writers'
    // TensorAccessor address the shards): no conversion. false: the conversion route (no native 2D plan fits)
    bool native2d = false;
};
// force: the call's plan when it is not a "gather" plan (nullopt: priced); ov: a gather plan's overrides
// ("gather:P=..,cs=..,ks=..,S=.."; empty for a plain "gather" or none); gather_asked: a "gather" plan was given.
// FIX-2: unforced (no plan, no gather) above BANDS_MAX_M, GATHER is not priced: the converted interleaved route runs
L1sChoice l1s_choice(
    const WeightLayout& w, const CostEpi& epi, std::optional<uint32_t> cb_room, uint32_t M, uint32_t th, bool in_l1,
    bool out_l1, bool in_sharded, bool out_sharded, bool force_2d, const std::optional<std::string>& force = std::nullopt,
    const std::map<std::string, uint32_t>& ov = {}, bool gather_asked = false, uint32_t in_mh = 0, uint32_t in_kw = 0,
    uint64_t out_sg = 0, uint64_t in_sg = 0);
// a ttnn conversion op's traced time (one per non-zero byte count): fixed + bytes at the measured rate [M] (_l1s)
inline constexpr double CONV_FIXED_US = 1.4, CONV_GBPS = 400.0;
inline double conversion_us(double in_bytes, double out_bytes) {
    double s = 0;
    for (double b : {in_bytes, out_bytes}) {
        if (b) {
            s += CONV_FIXED_US + b / (CONV_GBPS * 1e3);
        }
    }
    return s;
}
// NAT21 (DESIGN.md 2.82 "Price"; was NAT13's conversion_us over the bytes): ttnn's to_layout(ROW_MAJOR) of the
// [M, out_N] interleaved output (the row-major call's tiled route) priced as its program: ttnn::untilize's codegen
// factory (untilize_codegen_program_factory.cpp; bf16 / bf8, 32x32 tiles, interleaved; the native factories for
// fp32 are priced the same way). Its work units: one tile row split into ncol column blocks (build_2d_column, ncol the
// largest divisor of the tile width <= cores / tile rows), a single tile row over the cores (build_column_parallel), or
// whole tile rows round robin (build_main_split / build_with_unpadding). Each unit: the reader issues its tiles and
// waits for all (one batch), the compute untilizes them (pack_untilize_block: TL_U_INIT + TL_U_TILE per tile), the
// writer posts 32 row chunks and waits for their acks. Every core holds one unit in all the cells (64-110 cores), so
// the phases run one after the other on every core and their DRAM traffic shares the doors: each phase is the larger of
// one core's own chain and the busiest door's total (reads noc::door_read_cycles, writes noc::wr_door_cyc with its
// per-request floor). More units per core pipeline through the double-buffered CBs at the slowest phase. At f_ghz, the
// clock of the plan it follows (the firmware's 1 ms DVFS loop, as unary_after_us), plus the conversion op's traced
// fixed CONV_FIXED_US.
double rm_after_us(uint32_t M, uint32_t out_N, Dt odt, uint32_t cores, double f_ghz);
// NAT13: ttnn.unary_chain of a UNARY op over the [M, N] output (tt-metal's unary program: every worker core of the
// grid, its tiles round robin): the conversion op's bytes (read and write, cost::conversion_us) against its compute,
// the op's measured SFPU cycles per tile (hw::unary_table) plus the unpack (copy) and pack per tile, the per-core
// share of ceil(tiles / cores) at f_ghz, plus one application's init. NAT19 (NAT17-1): f_ghz is the call's own solved
// clock (plan_clock of the plan it follows: the firmware's DVFS loop runs at 1 ms, so the chain right after the matmul
// runs at the clock the matmul's load set), not F_MAX (Galaxy 293458: at the 75 W clock the F_MAX price was ~1.5 us low)
double unary_after_us(const ActKey& key, uint32_t M, uint32_t out_N, Dt odt, uint32_t cores, double f_ghz);
// NAT19: a plan's solved AICLK (GHz) from its reported terms (1D / 2D "f", a chunked 2D "chunk0.f", BANDS / ROWS
// "clk"); clk::price_clock() when it reports none
double plan_clock(const PlanC& p);
// NAT: a bias added after the call (modes without the fused bias: 2D / 1D / ROWS): one eltwise op over the output,
// priced as a conversion of its bytes read and written [A: the add runs at the conversion rate]
inline double bias_add_us(uint32_t M, uint32_t out_N, Dt odt) {
    const double ob = double(hw::dt_tile_bytes(odt, 32)) / 1024.0;
    return conversion_us(2.0 * double(M) * double(out_N) * ob, 0.0);
}

// _mlp.mlp_price: (fused us or nullopt, split us, the fused plan's choice)
struct MlpChoice {
    double split_us = 0;
    std::optional<double> fused_us;
    uint32_t csA = 1, csB = 1, roomA = 0, roomB = 0;
    BandsVariant vA, vB;
};
MlpChoice mlp_price(
    const WeightLayout& gu, const WeightLayout& dn, uint32_t M, uint32_t th, bool in_l1, bool out_l1,
    std::optional<uint32_t> room);

}  // namespace ttnn::experimental::prim::automatmul::cost
