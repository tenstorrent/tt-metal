// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _hw.py: Blackhole constants, the strip layout, the activation epilogue keys and core-geometry helpers.
// The cycle-model hooks here (mm_pair_cycles, act_cycles) are the compute side of every cost model: AICLK cycles per
// tile pair / per output tile on one core with resident operands, measured by one-core probes (amm_hw.cpp: each
// constant's source). Data movement is priced in model/noc.hpp, the clock in model/clock.hpp. DESIGN §1.6, §1.7, §2.8.

#pragma once

#include <cstdint>
#include <map>
#include <tuple>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if __has_include(<tt-metalium/vocabulary/core_coord.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/vocabulary/core_coord.hpp>
#else
#include <tt-metalium/core_coord.hpp>
#endif

#include "automatmul_weight_layout.hpp"

namespace tt {
enum class DataFormat : uint8_t;  // tt-metalium data_formats/data_format.hpp
}

namespace ttnn::experimental::prim::automatmul::hw {

inline constexpr uint32_t NUM_BANKS = 8;        // GDDR6 channels (DRAM banks) of a BH die. Spec: BH. DESIGN §1.4
inline constexpr uint32_t STRIPS_PER_BANK = 4;  // the prepared weight's strips per bank: a layout choice. DESIGN §2.2

// TB: bytes of one 32x32 weight tile (bf8 / bf4: mantissas + 64 B of shared exponents). Spec: tile formats; CAT L1-9.
// DESIGN §1.6.
uint32_t tile_bytes(WeightDtype d);  // TB
// NAT8: bytes of one 32 x tw weight tile (tw 16: half the datums and exponents), DRAM-aligned (64 B) as tt-metal's
// interleaved in1 CB pages (matmul_multicore_reuse_mcast_2d_program_factory.cpp in1_aligned_tile_size)
uint32_t tile_bytes(WeightDtype d, uint32_t tw);
std::vector<uint32_t> divisors(uint32_t x);
// 32 strip widths [bank][j], each q or q+1 tiles, bank sums balanced within one column
std::vector<std::vector<uint32_t>> strip_widths(uint32_t Nt);
std::vector<std::vector<uint32_t>> pair_widths(uint32_t Nt);

// Activation keys (_hw.act_key for the string forms, then act_variant with the default implementation bits).
std::optional<ActKey> act_key(const std::optional<std::string>& activation);
// exact (CLK task 2, DESIGN §2.47): the caller's compute_kernel_config asked math_approx_mode=False: tt-metal's
// fp32-accurate forms (as ACT_FAST=0) whatever ACT_FAST says
std::optional<ActKey> act_variant(const std::optional<ActKey>& key, Dt odt, bool exact = false);
bool is_pair(const std::optional<ActKey>& key);
uint32_t act_fast(const ActKey& key);
bool act_fastable(const ActKey& key);
// act_half: 0, or the rows every output tile's epilogue covers
uint32_t act_half(const std::optional<ActKey>& key, uint32_t M, uint32_t th);
// NAT15 (DESIGN.md 2.75): the rows of a [32, 16] output tile's epilogue (16: faces 0-1): act_half(key, 16, 16) for the
// bf16-grade forms, and 16 for tt-metal's exact silu too (amm_act.h runs its calculate_silu with VectorMode::R there)
uint32_t act_half_t16(const std::optional<ActKey>& key);
using Defines = std::vector<std::pair<std::string, std::string>>;
// odt (NAT12): the output dtype, for a UNARY key's tt-metal defines (get_defines' input dtype)
Defines act_defines(const std::optional<ActKey>& key, uint32_t half, Dt odt = Dt::BF16);
// NAT12: a UNARY key's defines builder (tt-metal's get_defines; amm_unary.cpp registers it at load, so the planner and
// program builders compile without ttnn's unary headers)
using UnaryDefinesFn = Defines (*)(const ActKey&, Dt);
UnaryDefinesFn& unary_defines_fn();
Defines fast_mm_defines(uint32_t th);
double out_scale(const std::optional<ActKey>& key, Dt odt);
// bytes of one th x 32 tile in dtype d (bf8: th 32 datums + th 2 exponents; bf4: th 16 + th 2)
uint32_t dt_tile_bytes(Dt d, uint32_t th);
// activation bytes per tile relative to a bf16 tile (the cost models' in0 bytes and in0 CBs scale by it)
double in_scale(Dt idt);
const char* dt_name(Dt d);
tt::DataFormat dt_format(Dt d);  // Float16_b / Float32 / Bfp8_b / Bfp4_b

// FIT2c (DESIGN §2.48): the matmul's per-subblock call, AICLK cycles: Dst acquire, the commit's math-idle stall, the
// Dst flip and address, spread over the subblock's pairs (mm_pair_cycles). K (stamped): CMO 267377 / 267397, one core,
// math per subblock = pairs x max(unpack, MVMUL) + 14-18 for every row-loop shape (1 x 1-8, 2 x 2-4, kd 1-16; full
// kernel median 16, math alone 14). C_MMB_PAIR: tt-metal's matmul_block (one MOP and a Dst offset write per tile) over
// the row MOP, per pair. K (stamped): mm_fast.h's one-core probe (HiFi2 34.3-34.9 vs 32.1-32.6, HiFi4 66.3 vs 64.1);
// CMO's 2 x 1 / 4 x 1 matmul_block subblocks 2.25-2.5 per pair.
inline constexpr double C_SUB_CALL = 16.0, C_MMB_PAIR = 2.2;
// TINY2 (DESIGN.md 2.78): matmul_block on 8 / 16-row activation tiles, AICLK cycles per (activation tile x 32x32
// weight tile) pair. K (stamped): one-core probe QB2 292943 (qb2-120-p01t01, scratchpad/tiny2/probe tp_mm.cpp: the BANDS
// spill loop's matmul_block calls over resident operands, wall-clock stamps per TRISC, the per-call slope from KB 4 and
// 16 K tiles per Dst acquire, every subblock 1x1..8x1, bf16 / bf8 / bf4 weights, bf16 / fp32 activations):
// - C_TINY_PH8 / PH16: per pair per fidelity phase (math-bound; HiFi2 22.1 / 24.1 at every subblock of >= 2 pairs,
//   HiFi4 46.1 / 48.1, i.e. 11.5 / 12.0 per phase; bf16 / bf8 weights and fp32 / bf16 activations alike)
// - C_TINY_UW + C_TINY_UA_ROW / sw: a wide subblock's unpack (bf4 LoFi 1x2..1x8: 19.1, 17.7, 17.2, 16.5, 16.1; 2x2..2x4
//   19.5, 17.7, 17.1); C_TINY_UA_COL + C_TINY_UW_REUSE / sh: a tall one's (2x1, 4x1, 8x1: 22.1, 21.4, 20.7; 3x2 / 4x2:
//   21.2 / 20.9); ua + C_TINY_U11: 1x1 (LoFi 27.0, both tile heights). The 32-row tiles are unchanged (the probe's
//   32-row matmul_block pair, 34.1-35.0 at HiFi2, is the existing form's 34.2).
inline constexpr double C_TINY_PH8 = 11.05, C_TINY_PH16 = 12.05;
// TINY4 (DESIGN.md 2.78 (a)): the 1D / 2D programs' matmul_block call on th-row activation tiles (one call per K tile
// per subblock; half-sync Dst): cycles per call, spread over the call's sh x sw pairs (cost2d pair_cycles below 32 rows).
// K (stamped): Galaxy 294411's calibrate role probe (the 2D program, ibw 8, pcm 4 x pcn 8; scratchpad/tiny2/data/j294411):
// cycles per pair 1x1 against 1x4 / 2x2 / 4x1 differ by 0.75 call: th 8 bf16 HiFi4 54.95 vs 49.57 (7.2), th 8 bf8 HiFi2
// 36.70 vs 25.51 (the 1x1 unpack-bound at ua + C_TINY_U11: 7.1), th 16 bf16 HiFi4 56.10 vs 51.71 (5.9, taken as the
// same term: one measured value per height would be finer); in situ, 1D M 64-128 x 8-row tiles (x_cmp variants):
// 1x1 / 4x1 at 1.13-1.17 at ibw 4 and 8 alike (a per-call cost, not per Dst acquire: no ibw dependence). The BANDS
// loop (full-sync Dst, TINY2's probe QB2 292943) shows <= 1 cycle per call: not added there (hw::mm_pair_cycles).
inline constexpr double C_TINY_MMB_CALL = 7.2;
inline constexpr double C_TINY_UW = 15.1, C_TINY_UA_ROW = 8.0, C_TINY_UA_COL = 20.35, C_TINY_UW_REUSE = 2.8,
                        C_TINY_U11 = 11.0;

// Compute cycles per (activation tile x 32x32 weight tile) step (_hw.mm_pair_cycles); fast: nullopt = fast_mm(th) and
// sw >= sh.
// = max(unpack, MVMUL) + a per-call cost: the unpacker and the FPU overlap, so the slower binds (amm_hw.cpp).
double mm_pair_cycles(
    uint32_t th, uint32_t sh, uint32_t sw, Fidelity fid, uint32_t w_tile_bytes, uint32_t kdepth = 16,
    std::optional<bool> fast = std::nullopt);
uint32_t mvmul_phases(Fidelity fid);
// TINY10 (DESIGN.md 2.97): the measured tiny-tile pair / pack / TDP duty in the price (default); debug hook TINY_PAIR=0:
// the head's pricing before 2.97 (the 32-row pair's max(unpack, MVMUL), the 32-row pack, every cycle at duty_k), A / B only
bool tiny_pair_on();
// TINY12 (DESIGN.md 2.97): the BANDS planner's own pricing scope. BANDS chooses among its own plans (P / cs / ks,
// variant, and every BANDS-vs-BANDS comparison: the K-split tweak, the half-tile view, the fused MLP's chain) with the
// pricing before 2.97 (no tiny pair / pack / BANDS duty_k, no per-core launch term, no NoC1 weight link term); only the
// plan it chooses is re-priced with them for the comparison against the other modes (1D / 2D / ROWS), and only on th-row
// tiles (th < 32, where those terms were measured). A thread-local scope (as the fabric bit) set by the planner around
// its BANDS walks. Debug hook BANDS_XP: "0" no scope and no re-price (2.97's TINY11 pricing everywhere, A / B only),
// "all" the re-price on 32-row tiles too (offline study only); default: th < 32.
namespace scope_detail {
inline thread_local bool t_bands_head = false;
}  // namespace scope_detail
inline bool bands_head_scope() { return scope_detail::t_bands_head; }
struct BandsHeadScope {
    bool old;
    explicit BandsHeadScope(bool on) : old(scope_detail::t_bands_head) { scope_detail::t_bands_head = on; }
    ~BandsHeadScope() { scope_detail::t_bands_head = old; }
    BandsHeadScope(const BandsHeadScope&) = delete;
    BandsHeadScope& operator=(const BandsHeadScope&) = delete;
};
// BANDS_XP: 0 off (no scope, no re-price), 1 th < 32 (default), 2 every tile height
int bands_xp_mode();
// the scope's on / off for a BANDS walk
inline bool bands_scoped() { return bands_xp_mode() != 0; }
// whether a BANDS plan on th-row tiles chosen in the scope is re-priced for the cross-mode comparison
inline bool bands_xreprice(uint32_t th) { return bands_xp_mode() == 2 || (bands_xp_mode() == 1 && th < 32); }
// NAT14 (DESIGN.md 2.79): the FPU's MVMUL cycles of one tile pair, the TDP duty's numerator: 16 per fidelity phase on a
// 32-row in0 tile (4 face pairs x 4 cycles, 8-row groups); 8 per phase on an in0 tile of <= 16 rows, both th 8 and th 16
// (Spec: llk_math_matmul.h's 16x32 in0 class; TINY2's one-core probe QB2 292943: 11.05 / 12.05 cycles per pair per phase)
inline uint32_t mvmul_pair_cycles(uint32_t th, Fidelity fid) { return (th < 32 ? 8u : 16u) * mvmul_phases(fid); }
// Pack-thread cycles per output tile of the epilogue (_hw.act_cycles); half: act_half's rows (0: whole tiles)
// (SFPU cycles are not counted as TDP activity: SFPU power is far below FPU power. DESIGN §1.7.)
double act_cycles(const std::optional<ActKey>& key, uint32_t half);
// NAT12: the epilogue cycles per output tile as the cost models take them (act_cyc): >= 0 a pack-thread epilogue (the
// pack thread's pass before each final subblock's pack, amm_act.h), < 0 (its magnitude) a math-thread one (a UNARY key:
// tt-metal's SFPU op before each final subblock's commit, amm_epi.h AMM_MATH_EPI): the models add act_math_part to the
// math thread's share of each final subblock and act_pack_part to the pack side's
// half (NAT8 merge): act_half's rows for a pack-thread form (a UNARY key ignores it: tt-metal's form runs on whole tiles)
double act_cyc_arg(const std::optional<ActKey>& key, uint32_t half = 0);
// NAT12: a UNARY key's math-thread cycles per tile and per application, and the op's name as measured (amm_hw.cpp
// unary_table; throws std::invalid_argument for an op the table does not hold)
struct UnaryCycles {
    const char* name = "";
    double tile = 0.0, call = 0.0;
};
const std::map<std::tuple<uint32_t, uint32_t, uint32_t>, UnaryCycles>& unary_table();
UnaryCycles unary_cycles(const ActKey& key);
inline double act_pack_part(double act_cyc) { return act_cyc > 0.0 ? act_cyc : 0.0; }
inline double act_math_part(double act_cyc) { return act_cyc < 0.0 ? -act_cyc : 0.0; }
// extra cycles on a core that packs `tiles` final output tiles (_hw.act_tail_cycles)
double act_tail_cycles(const std::optional<ActKey>& key, uint32_t tiles, uint32_t M, uint32_t th);
uint32_t out_tile_bytes(uint32_t th, Dt odt);
// NAT8: an output tile th x tw (tw 16: tt-metal's [th, 16] output tile of a 32x16-tile weight)
inline uint32_t out_tile_bytes(uint32_t th, Dt odt, uint32_t tw) { return out_tile_bytes(th, odt) * tw / 32; }
// ISR-7: fp32 Dst unless the weight's layout asks for a bf16 one (WeightLayout::dst_fp32 false, the caller's
// compute_kernel_config) and the output is bf16 (an fp32 output keeps the fp32 accumulator); the partials CBs follow
inline bool dst_fp32(bool w_dst_fp32, bool fp32_out) { return w_dst_fp32 || fp32_out; }
inline uint32_t part_tile_bytes(uint32_t th, bool dst32) { return th * 32 * (dst32 ? 4 : 2); }


// HRV2 (DESIGN.md 2.53): the column model every plan is priced and placed on, the same on every die (planning does not
// depend on the die's harvest; user, 2026-12-17). Logical column x sits at NoC0 column model_columns(gx)[x]: 1-6 west of
// the DRAM column (x 9), then 10, 11, ... (a die with 6 west columns: column 7 and the easternmost harvested). The west
// column count is what moves the prices; 6 is the minimax choice over the known dies (5-7 on p300c, 6-7 on Galaxy:
// DESIGN.md 2.53). A die's true column of logical x is the model's or up to 2 Tensix columns away.
std::vector<int> model_columns(uint32_t gx);
// the first logical column of banks 4-7's readers (WeightLayout::readers): 7, east of the DRAM column on every die (a
// die has at most 7 west columns); the column model prices them there
uint32_t model_east_anchor(uint32_t gx);

// all logical cores of the bounding box of `cores`, y-major (bbox_cores)
std::vector<Core> bbox_cores(const std::vector<Core>& cores);
// cores -> few rectangles (rects_crs)
tt::tt_metal::CoreRangeSet rects_crs(const std::vector<Core>& cores);

}  // namespace ttnn::experimental::prim::automatmul::hw
