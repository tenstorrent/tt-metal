// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// pack: Dest tiles -> L1, tile by tile, in the packer's formats, with relu and L1 accumulation.
//
//   pack_params              formats, faces, tile size, relu, l1_acc (Off/On/Runtime), sum_tiles, steps
//   pack_params_from(Plan)   the Plan's pack part
//   pack_configure<P, T>()   waits for the packer, then strides, formats, relu, L1 accumulation, counters, tile
//                            header, address modifiers and the MOP (T tiles per run, default one)
//   pack_execute<P, T>(...)  every tile of a rows x cols block: Dest offset and W counter from the source row,
//                            L1 address from the block's base and tile-row step. sum_tiles: every tile into one.
//                            Rows of 2+ tiles of a flat format (bf16/fp16/fp32, 32x32): one MOP run per row
//                            (1.0's blocked pack): T = cols when cols is compile time, else the MOP's face count
//                            is set per call.
//
// Tilize's results (src_layout): DestRowPairs packs each tile with 1.0's tilize MOP (Z steps two faces; per row
// pair interfaces 0101 then 1010 read the left and right halves), tile by tile like a Tiled src. DestStrided packs
// the whole fast-tilize chunk with one MOP: strided Dest reads (Y = 64 rows, Z = 16 datums, W = 32 datums), a
// 16-PACR tile replay and a 4-instruction replay that moves the L1 address on by a tile, as 1.0's fast tilize.

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_lib/configured.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/gpr_map.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/limits.h"
#include "llk_lib/thread.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct pack_params
{
    DataFormat writes            = DataFormat::Invalid; // L1
    DataFormat in_format         = DataFormat::Invalid; // what the packer reads Dest as
    bool dest_fp32               = false;
    std::uint32_t face_r_dim     = 16;
    std::uint32_t num_faces      = 4;
    std::uint32_t tile_bytes     = 0;
    Relu relu                    = Relu::None;
    std::uint32_t relu_threshold = 0;
    Toggle l1_acc                = Toggle::Off;
    bool sum_tiles               = false;
    std::uint32_t dst_row_step   = 0;
    std::uint32_t src_tile_rows  = 64;
    Layout src_layout            = Layout::Tiled;
    std::uint32_t strided_tiles  = 0; // DestStrided: the chunk's tiles (one MOP)
};

constexpr pack_params pack_params_from(const Plan& p)
{
    return pack_params {
        p.pack.writes,
        p.pack.in_format,
        p.pack.dest_fp32,
        p.pack.face_r_dim,
        p.pack.num_faces,
        p.pack.tile_bytes,
        p.pack.relu,
        p.pack.relu_threshold,
        p.pack.l1_acc,
        p.pack.sum_tiles,
        p.pack.dst_row_step,
        p.pack.src_tile_rows,
        p.pack.src_layout,
        p.pack.src_layout == Layout::DestStrided ? p.work.tile_cols : 0};
}

namespace pack_detail
{

constexpr bool is_fp8_e4m3(const DataFormat f)
{
    return (static_cast<std::uint32_t>(f) & 0x1f) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3);
}

// The packer's In_data_format (FP8 E4M3 reads Dest as Float16).
constexpr std::uint32_t hw_in_format(const pack_params& p)
{
    return is_fp8_e4m3(p.writes) ? platform::format_code(DataFormat::Float16) : platform::format_code(p.in_format);
}

constexpr std::uint32_t config_word0(const pack_params& p)
{
    // On the 4-bit code, as 1.0 (masked_data_format): UInt8 is Int8's code, Fp8_e4m3 Lf8's. With an exponent
    // section the packer starts a UInt8 tile 64 bytes into its L1 slot.
    const std::uint32_t code  = platform::format_code(p.writes);
    const bool no_exp_section = code == platform::format_code(DataFormat::Lf8) || code == platform::format_code(DataFormat::Int8);
    return (no_exp_section ? 0u : p.num_faces) << 16;
}

constexpr std::uint32_t config_word2(const pack_params& p)
{
    return 1u /* uncompressed */ | (platform::format_code(p.writes) << 4) | (hw_in_format(p) << 8);
}

constexpr std::uint32_t dest_read_ctrl(const pack_params& p)
{
    const bool src_32b  = p.in_format == DataFormat::Int32 || p.in_format == DataFormat::UInt32 || p.in_format == DataFormat::Float32;
    const bool src_int8 = p.in_format == DataFormat::Int8 || p.in_format == DataFormat::UInt8;
    const bool is_a_src = p.in_format == DataFormat::Float16 || p.in_format == DataFormat::Bfp8 || p.in_format == DataFormat::Bfp4 ||
                          p.in_format == DataFormat::Bfp2 || p.in_format == DataFormat::Lf8;
    std::uint32_t v = 0;
    v |= (src_32b || p.dest_fp32) ? 1u : 0u;
    v |= p.writes == DataFormat::UInt8 ? 2u : 0u;
    v |= (!(p.dest_fp32 || src_32b) && src_int8) ? 4u : 0u;
    v |= ((p.dest_fp32 && p.in_format == DataFormat::Float16) || (!is_a_src && is_fp8_e4m3(p.writes))) ? 8u : 0u;
    return v;
}

// Row-blocked pack (1.0's blocked MOP, llk_pack_init(num_tiles)): a row of tiles that are consecutive in Dest and
// adjacent in L1 packs with one MOP run whose face loop walks on through the row's tiles (Z), closing only the
// last one. The bytes equal tile-by-tile packs only where an L1 tile is its four faces back to back: formats
// without an exponent section or 8-bit start offset. At most a Dest half of tiles per run (1.0's asserts).
constexpr bool row_blockable(const pack_params& p)
{
    const bool flat_tile = p.writes == DataFormat::Float16_b || p.writes == DataFormat::Float16 || p.writes == DataFormat::Float32;
    return p.src_layout == Layout::Tiled && !p.sum_tiles && p.num_faces == 4 && p.face_r_dim == 16 && p.src_tile_rows == 64 && flat_tile;
}

constexpr std::uint32_t max_row_tiles(const pack_params& p)
{
    return p.in_format == DataFormat::Float32 ? 4 : 8;
}

// Negative control (tests only): a blocked row starts one Dest tile late.
#if defined(LLK2_TEST_PACK_BLOCKED_NEG)
inline constexpr std::uint32_t blocked_src_skew = 1;
#else
inline constexpr std::uint32_t blocked_src_skew = 0;
#endif

// The tiles one MOP run packs for a block whose rows are Cols wide: the row when Cols is compile time and the
// row may be blocked, else one (a run-time row count is set per call by pack_execute).
// A dense block (its tile rows adjacent in L1, dst_row_step == Cols) of at most a run's tiles is one row of
// Rows x Cols tiles (spec experiment A2: a dense run of tiles in one MOP).
template <pack_params P, class Rows, class Cols>
constexpr std::uint32_t mop_tiles()
{
    if constexpr (row_blockable(P) && is_ct_v<Cols> && is_ct_v<Rows>)
    {
        if constexpr (Rows::value > 1 && P.dst_row_step == Cols::value && Rows::value * Cols::value <= max_row_tiles(P))
        {
            return Rows::value * Cols::value;
        }
        return (Cols::value >= 2 && Cols::value <= max_row_tiles(P)) ? Cols::value : 1;
    }
    else if constexpr (row_blockable(P) && is_ct_v<Cols>)
    {
        return (Cols::value >= 2 && Cols::value <= max_row_tiles(P)) ? Cols::value : 1;
    }
    else
    {
        return 1;
    }
}

// Sum form (spec experiment B3): a sum_tiles pack of a compile-time block of N >= 2 tiles packs the first tile with
// its PACRs issued one by one and the other N - 1 with one MOP run. Every tile closes (Last), so the packer takes its
// output address from L1_Dest_addr again for the next tile: each tile lands on the same L1 tile, added there by the
// L1 accumulation that is switched on after the first. Y walks the Dest rows linearly through the tiles (Ystride is
// one row: face f's row r of tile t is Y = 64 t + 16 f + r), and the run's final PACR clears Y and Z.
constexpr bool sum_blockable(const pack_params& p)
{
    return p.sum_tiles && p.src_layout == Layout::Tiled && p.num_faces == 4 && p.face_r_dim == 16 && p.src_tile_rows == 64;
}

// The tiles the sum form's MOP runs over (all but the first), or 0 for the per-tile path.
template <pack_params P, class Rows, class Cols>
constexpr std::uint32_t sum_mop_tiles()
{
    if constexpr (sum_blockable(P) && is_ct_v<Rows> && is_ct_v<Cols>)
    {
        return Rows::value * Cols::value >= 2 ? Rows::value * Cols::value - 1 : 0;
    }
    else
    {
        return 0;
    }
}

constexpr std::uint32_t pacr(const std::uint32_t addr_mod, const std::uint32_t last)
{
    return TT_OP_PACR(
        ckernel::p_pacr::CFG_CTXT_0,
        ckernel::p_pacr::NO_ROW_PAD_ZERO,
        ckernel::p_pacr::DST_ACCESS_NORMAL_MODE,
        addr_mod,
        ckernel::p_pacr::ADDR_CNT_CTXT_0,
        ckernel::p_pacr::P_ZERO_OUTPUT_DISABLED,
        ckernel::p_pacr::ALL_INTF_ACTIVE,
        0,
        0,
        0,
        0,
        last);
}

#if defined(LLK2_PACK_KEEP_BASE)
// LLK2_PACK_KEEP_BASE: the pack thread's L1 accumulation switch as last written (2: unknown).
inline std::uint32_t held_l1_acc = 2;
#endif

inline __attribute__((always_inline)) void set_l1_acc(const std::uint32_t on)
{
#if defined(LLK2_PACK_KEEP_BASE)
    held_l1_acc = on;
#endif
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Pack_L1_Acc)>(on);
#if !defined(TT_METAL_TTSIM) // ttsim does not model PACK_GLOBAL_CFG_CTL
    platform::rmw<LLK2_FIELD(PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain)>(on);
#endif
}

} // namespace pack_detail

namespace pack_detail
{

// One PACR of tilize's packs: interfaces, strided reads, concatenated rows (megarow).
constexpr std::uint32_t pacr_ex(
    const std::uint32_t access, const std::uint32_t addr_mod, const std::uint32_t intf, const std::uint32_t megarow, const std::uint32_t last)
{
    return TT_OP_PACR(
        ckernel::p_pacr::CFG_CTXT_0,
        ckernel::p_pacr::NO_ROW_PAD_ZERO,
        access,
        addr_mod,
        ckernel::p_pacr::ADDR_CNT_CTXT_0,
        ckernel::p_pacr::P_ZERO_OUTPUT_DISABLED,
        intf,
        0,
        megarow,
        ckernel::p_pacr::NO_CTXT_CTRL,
        0,
        last);
}

constexpr std::uint32_t intf_even = 0b0101;
constexpr std::uint32_t intf_odd  = 0b1010;
constexpr std::uint32_t normal    = ckernel::p_pacr::DST_ACCESS_NORMAL_MODE;
constexpr std::uint32_t strided   = ckernel::p_pacr::DST_ACCESS_STRIDED_MODE;

inline constexpr hal::replay::BufferRange row_pairs_replay {0, 15};
inline constexpr hal::replay::BufferRange strided_tile_replay {0, 16};
inline constexpr hal::replay::BufferRange strided_addr_replay {16, 4};

// A DestRowPairs tile: per half tile (two faces) 7 + 1 PACRs on even interfaces, 7 + 1 on odd ones; the last
// one steps Z by two faces, and closes the tile on the second half.
template <pack_params P>
inline __attribute__((always_inline)) void tilize_pack_program()
{
    static_assert(P.num_faces == 4 && P.face_r_dim == 16, "pack: tilize results are 32x32 tiles");
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 4, 0, 0, 0);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_1, 0, 1, 0, 0);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_2, 0, 1, 1, 0);
    hal::replay::record<row_pairs_replay>(
        []() __attribute__((always_inline))
        {
            for (std::uint32_t i = 0; i < 7; i++)
            {
                platform::issue<pacr_ex(normal, ckernel::ADDR_MOD_0, intf_even, 1, 0)>();
            }
            platform::issue<pacr_ex(normal, ckernel::ADDR_MOD_1, intf_even, 1, 0)>();
            for (std::uint32_t i = 0; i < 7; i++)
            {
                platform::issue<pacr_ex(normal, ckernel::ADDR_MOD_0, intf_odd, 1, 0)>();
            }
        });
    hal::mop::program(
        hal::mop::loop(
            2,
            hal::mop::loop(1, static_cast<std::uint32_t>(hal::replay::get_operation<row_pairs_replay>()), pacr_ex(normal, ckernel::ADDR_MOD_2, intf_odd, 0, 0)))
            .patch(hal::mop::last_inner, pacr_ex(normal, ckernel::ADDR_MOD_2, intf_odd, 0, 0))
            .patch(hal::mop::last_outer, pacr_ex(normal, ckernel::ADDR_MOD_2, intf_odd, 0, 1)));
}

// One face of a strided tile: three row reads, then the face end (its address modifier; Last on the tile's end).
template <std::uint32_t EndMod, std::uint32_t Last>
inline __attribute__((always_inline)) void strided_face()
{
    platform::issue<pacr_ex(strided, ckernel::ADDR_MOD_0, ckernel::p_pacr::ALL_INTF_ACTIVE, 0, 0)>();
    platform::issue<pacr_ex(strided, ckernel::ADDR_MOD_0, ckernel::p_pacr::ALL_INTF_ACTIVE, 0, 0)>();
    platform::issue<pacr_ex(strided, ckernel::ADDR_MOD_0, ckernel::p_pacr::ALL_INTF_ACTIVE, 0, 0)>();
    platform::issue<pacr_ex(strided, EndMod, ckernel::p_pacr::ALL_INTF_ACTIVE, 0, Last)>();
}

// A DestStrided chunk: per tile the 16-PACR replay (4 per face; face ends step Z, or Y by 4 rows between the face
// rows), then W += 1 and the L1 address replay.
template <pack_params P>
inline __attribute__((always_inline)) void strided_pack_program()
{
    static_assert(P.strided_tiles >= 2 && P.strided_tiles <= 4, "pack: a fast tilize chunk is 2..4 tiles");
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 1, 0, 0, 0);
    ckernel::addr_mod_pack_t {.y_src = {.incr = 0, .clr = 1, .cr = 1}, .z_src = {.incr = 0, .clr = 1}}.set(ckernel::ADDR_MOD_1);
    ckernel::addr_mod_pack_t {.y_src = {.incr = 4, .clr = 0, .cr = 1}, .z_src = {.incr = 0, .clr = 1}}.set(ckernel::ADDR_MOD_2);
    ckernel::addr_mod_pack_t {.y_src = {.incr = 0, .clr = 0, .cr = 1}, .z_src = {.incr = 1, .clr = 0}}.set(ckernel::ADDR_MOD_3);
    hal::replay::record<strided_tile_replay>(
        []() __attribute__((always_inline))
        {
            strided_face<ckernel::ADDR_MOD_3, 0>();
            strided_face<ckernel::ADDR_MOD_2, 0>();
            strided_face<ckernel::ADDR_MOD_3, 0>();
            strided_face<ckernel::ADDR_MOD_1, 1>();
        });
    hal::replay::record<strided_addr_replay>(
        []() __attribute__((always_inline))
        {
            platform::issue<TT_OP_ADDDMAREG(0, gpr::pack::output_addr, gpr::pack::output_addr, ckernel::p_gpr_pack::OUTPUT_ADDR_OFFSET)>();
            platform::issue<TT_OP_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::THCON)>();
            platform::issue<TT_OP_WRCFG(gpr::pack::output_addr, 0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32)>();
            platform::issue<TT_OP_NOP>();
        });
    gpr::set_lo<ckernel::p_gpr_pack::OUTPUT_ADDR_OFFSET>(P.tile_bytes >> 4);
    constexpr std::uint32_t next_tile = TT_OP_ADDRCRZW(ckernel::p_setadc::PAC, 0, 0, 1, 0, 0b0010);
    hal::mop::program(hal::mop::loop(
                          P.strided_tiles,
                          TT_OP_ADDRCRZW(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0011),
                          hal::mop::loop(1, static_cast<std::uint32_t>(hal::replay::get_operation<strided_tile_replay>()), next_tile),
                          static_cast<std::uint32_t>(hal::replay::get_operation<strided_addr_replay>()),
                          TT_OP_NOP)
                          .patch(hal::mop::last_inner, next_tile)
                          .patch(hal::mop::last_outer, next_tile));
}

} // namespace pack_detail

#if defined(LLK2_PACK_KEEP_BASE)
template <pack_params P, std::uint32_t Tiles = 1, std::uint32_t SumRest = 0>
inline void pack_configure_full()
#else
template <pack_params P, std::uint32_t Tiles = 1, std::uint32_t SumRest = 0>
inline void pack_configure()
#endif
{
    using namespace pack_detail;
    static_assert(P.face_r_dim == 16, "pack: partial faces are not ported");
    static_assert(Tiles == 1 || (row_blockable(P) && Tiles <= max_row_tiles(P)), "pack: a blocked MOP needs a row-blockable plan");
    static_assert(P.num_faces == 1 || P.num_faces == 2 || P.num_faces == 4, "pack: 1, 2 or 4 faces");
    configured::forget();

    // Nothing of an earlier pack may still read the config being changed.
#if !defined(LLK2_ABL_PK) // timing ablation (wrong results possible): no drain before a pack configure
    hal::sync::wait::stall<hal::sync::StallTarget::Pack, hal::sync::StallCondition::PackerIdle>();
    hal::sync::wait::thread_idle();
#endif

    // Source strides: row, face, tile.
    constexpr std::uint32_t x = platform::datum_step_bytes(P.in_format);
    constexpr std::uint32_t y = P.src_layout == Layout::DestStrided ? 64 * 16 * x : 16 * x;
    constexpr std::uint32_t z = P.src_layout == Layout::DestStrided ? 16 * x : (P.src_layout == Layout::DestRowPairs ? 32 * y : 16 * y);
    constexpr std::uint32_t w = P.src_layout == Layout::DestStrided ? 32 * x : 1024 * x;
    gpr::set<gpr::pack::tmp0>(y << PCK0_ADDR_CTRL_XY_REG_0_Ystride_SHAMT);
    gpr::set_lo<gpr::pack::tmp1>(z << PCK0_ADDR_CTRL_ZW_REG_0_Zstride_SHAMT);
    gpr::set_hi<gpr::pack::tmp1>(((w << PCK0_ADDR_CTRL_ZW_REG_0_Wstride_SHAMT) >> 16));
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::tmp0, PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32>();
    platform::wrcfg<gpr::pack::tmp1, PCK0_ADDR_CTRL_ZW_REG_0_Zstride_ADDR32>();
    platform::wrcfg<gpr::zero, PCK0_ADDR_CTRL_XY_REG_1_Xstride_ADDR32>();
    platform::wrcfg<gpr::zero, PCK0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>();
    platform::issue<TT_OP_NOP>();
    platform::issue<TT_OP_NOP>();

    // Fields shared with other threads, under the RMW mutex: FP8 mode, the Dest format, relu.
    hal::sync::mutex::acquire<hal::sync::Mutex::M0>();
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Pac_LF8_4b_exp)>(is_fp8_e4m3(P.writes) ? 1 : 0);
    platform::rmw<LLK2_FIELD(ALU_FORMAT_SPEC_REG2_Dstacc)>(hw_in_format(P));
    platform::rmw<platform::state_field<ALU_FORMAT_SPEC_REG_Dstacc_val_ADDR32, ALU_FORMAT_SPEC_REG_Dstacc_val_SHAMT, 0x7c00>>(0);
    platform::rmw<platform::state_field<STACC_RELU_ApplyRelu_ADDR32, STACC_RELU_ApplyRelu_SHAMT, 0x3ffffcu>>(
        static_cast<std::uint32_t>(P.relu) | ((P.relu_threshold & 0xffff) << 4));
    hal::sync::mutex::release<hal::sync::Mutex::M0>();

    // Packer formats and sections.
    constexpr bool exp_threshold_on = P.dest_fp32 && platform::is_bfp_a(P.writes);
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Exp_threshold_en)>(exp_threshold_on ? 1 : 0);
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Exp_threshold)>(exp_threshold_on ? 113 : 0);
    platform::store_word<THCON_SEC0_REG1_Row_start_section_size_ADDR32>(config_word0(P));
    platform::store_word<THCON_SEC0_REG1_Row_start_section_size_ADDR32 + 2>(config_word2(P));
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
    pack_detail::set_l1_acc(P.l1_acc == Toggle::On ? 1 : 0);
    platform::store_word<PCK_DEST_RD_CTRL_Read_32b_data_ADDR32>(dest_read_ctrl(P));
    gpr::set<gpr::pack::exp_sec_size>(P.num_faces << THCON_SEC0_REG8_Exp_section_size_SHAMT);

    // One read per XY plane (Blackhole has one packer), no edge masking, every row to row-set 0.
    platform::store_word<PACK_COUNTERS_SEC0_pack_per_xy_plane_ADDR32>(1u << PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_SHAMT);
    platform::store_word<PCK_EDGE_OFFSET_SEC0_mask_ADDR32>(0xffff);
    platform::store_word<TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32>(0);
    platform::store_word<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32>(0);

    // Tile header: the tile size in 16-byte words.
    gpr::set<gpr::pack::tile_header>(P.tile_bytes >> 4);
    gpr::set<gpr::pack::tile_header + 1>(0);
    gpr::set<gpr::pack::tile_header + 2>(0);
    gpr::set<gpr::pack::tile_header + 3>(0);

    // Shared math address modifiers (the packer thread sets them too, as 1.0 does).
    platform::set_math_addr_mod(ckernel::ADDR_MOD_7, 0, 0, 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);

    if constexpr (P.src_layout == Layout::DestRowPairs)
    {
        tilize_pack_program<P>();
    }
    else if constexpr (P.src_layout == Layout::DestStrided)
    {
        strided_pack_program<P>();
    }
    else
    {
        // Source walk: 4 rows per PACR; next face; next tile. Tiles > 1: the face walk runs on through a row of
        // tiles and only the last face closes (1.0's blocked MOP).
        platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 4, 0, 0, 0);
        platform::set_pack_addr_mod(ckernel::ADDR_MOD_1, 0, 1, 0, 1);
        platform::set_pack_addr_mod(ckernel::ADDR_MOD_2, 0, 1, 1, 0);
        if constexpr (SumRest > 1)
        {
            // Sum form: SumRest tiles of 16 PACRs, Y on by 4 rows each, every tile closed, the last also clearing Y, Z.
            hal::mop::program(hal::mop::loop(SumRest, hal::mop::loop(16, pacr(ckernel::ADDR_MOD_0, 0)))
                                  .patch(hal::mop::last_inner, pacr(ckernel::ADDR_MOD_0, 1))
                                  .patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
        }
        else if constexpr (SumRest == 1)
        {
            hal::mop::program(hal::mop::loop(1, hal::mop::loop(16, pacr(ckernel::ADDR_MOD_0, 0))).patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
        }
        else
        {
            hal::mop::program(hal::mop::loop(P.num_faces * Tiles, hal::mop::loop(P.face_r_dim >> 2, pacr(ckernel::ADDR_MOD_0, 0)))
                                  .patch(hal::mop::last_inner, pacr(ckernel::ADDR_MOD_2, 0))
                                  .patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
        }
    }
    platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::PAC, 15, 0x0)>();

    // Counters from zero.
    platform::issue<TT_OP_SETADCXY(0b100, 0, 0, 0, 0, 0b1011)>();
    platform::issue<TT_OP_SETADCZW(0b100, 0, 0, 0, 0, 0b1111)>();
}

#if defined(LLK2_PACK_KEEP_BASE)
// Kernel opt-in (spec experiment, A1 for the packer, the configured state split in parts): the pack thread keeps
// what its packer is configured for, in three parts, and a Tiled pack writes only the parts that differ:
//   base    everything but relu, L1 accumulation and the MOP: strides, formats, Dest format, exponent threshold,
//           sections, counters per plane, edge masks, tile header, the address modifiers. Written (behind the
//           drain of the packer and the thread, as a full configure) only when another base is held: in a kernel
//           whose packs share one base (SDPA: bf16 from a 16-bit Dest) once per launch.
//   relu    the ReLU word, behind an in-stream wait for the packer (no thread drain).
//   l1_acc  the accumulation switch, likewise (set_l1_acc keeps held_l1_acc in step everywhere).
//   MOP     the pack MOP, programmed (behind the MOP expander) only when another shape is held.
// A non-Tiled pack (tilize results) configures in full and forgets the state. Only for kernels whose pack thread
// writes the packer's config through pack() alone (the SDPA kernels: packs and vec functions on pack). Kernel .bss is
// zeroed at every launch, so every launch starts with nothing held.
namespace pack_detail
{
inline const char* held_base   = nullptr;
inline const char* held_mop    = nullptr;
inline std::uint32_t held_relu = 0xffffffffu;
template <pack_params B>
inline constexpr char base_tag = 0;
template <std::uint32_t Faces, std::uint32_t Tiles, std::uint32_t SumRest>
inline constexpr char mop_tag = 0;

constexpr pack_params base_of(const pack_params& p)
{
    return pack_params {
        p.writes, p.in_format, p.dest_fp32, p.face_r_dim, p.num_faces, p.tile_bytes, Relu::None, 0, Toggle::Off, false, 0, p.src_tile_rows, p.src_layout, 0};
}

constexpr std::uint32_t relu_word(const pack_params& p)
{
    return static_cast<std::uint32_t>(p.relu) | ((p.relu_threshold & 0xffff) << 4);
}

// The base of a Tiled pack (one copy per base, not per plan).
template <pack_params B>
__attribute__((noinline)) void pack_configure_base()
{
    hal::sync::wait::stall<hal::sync::StallTarget::Pack, hal::sync::StallCondition::PackerIdle>();
    hal::sync::wait::thread_idle();
    constexpr std::uint32_t x = platform::datum_step_bytes(B.in_format);
    constexpr std::uint32_t y = 16 * x;
    constexpr std::uint32_t z = 16 * y;
    constexpr std::uint32_t w = 1024 * x;
    gpr::set<gpr::pack::tmp0>(y << PCK0_ADDR_CTRL_XY_REG_0_Ystride_SHAMT);
    gpr::set_lo<gpr::pack::tmp1>(z << PCK0_ADDR_CTRL_ZW_REG_0_Zstride_SHAMT);
    gpr::set_hi<gpr::pack::tmp1>(((w << PCK0_ADDR_CTRL_ZW_REG_0_Wstride_SHAMT) >> 16));
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::tmp0, PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32>();
    platform::wrcfg<gpr::pack::tmp1, PCK0_ADDR_CTRL_ZW_REG_0_Zstride_ADDR32>();
    platform::wrcfg<gpr::zero, PCK0_ADDR_CTRL_XY_REG_1_Xstride_ADDR32>();
    platform::wrcfg<gpr::zero, PCK0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>();
    platform::issue<TT_OP_NOP>();
    platform::issue<TT_OP_NOP>();
    hal::sync::mutex::acquire<hal::sync::Mutex::M0>();
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Pac_LF8_4b_exp)>(is_fp8_e4m3(B.writes) ? 1 : 0);
    platform::rmw<LLK2_FIELD(ALU_FORMAT_SPEC_REG2_Dstacc)>(hw_in_format(B));
    platform::rmw<platform::state_field<ALU_FORMAT_SPEC_REG_Dstacc_val_ADDR32, ALU_FORMAT_SPEC_REG_Dstacc_val_SHAMT, 0x7c00>>(0);
    hal::sync::mutex::release<hal::sync::Mutex::M0>();
    constexpr bool exp_threshold_on = B.dest_fp32 && platform::is_bfp_a(B.writes);
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Exp_threshold_en)>(exp_threshold_on ? 1 : 0);
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Exp_threshold)>(exp_threshold_on ? 113 : 0);
    platform::store_word<THCON_SEC0_REG1_Row_start_section_size_ADDR32>(config_word0(B));
    platform::store_word<THCON_SEC0_REG1_Row_start_section_size_ADDR32 + 2>(config_word2(B));
    platform::store_word<PCK_DEST_RD_CTRL_Read_32b_data_ADDR32>(dest_read_ctrl(B));
    gpr::set<gpr::pack::exp_sec_size>(B.num_faces << THCON_SEC0_REG8_Exp_section_size_SHAMT);
    platform::store_word<PACK_COUNTERS_SEC0_pack_per_xy_plane_ADDR32>(1u << PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_SHAMT);
    platform::store_word<PCK_EDGE_OFFSET_SEC0_mask_ADDR32>(0xffff);
    platform::store_word<TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32>(0);
    platform::store_word<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32>(0);
    gpr::set<gpr::pack::tile_header>(B.tile_bytes >> 4);
    gpr::set<gpr::pack::tile_header + 1>(0);
    gpr::set<gpr::pack::tile_header + 2>(0);
    gpr::set<gpr::pack::tile_header + 3>(0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_7, 0, 0, 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 4, 0, 0, 0);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_1, 0, 1, 0, 1);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_2, 0, 1, 1, 0);
    held_base = &base_tag<B>;
}
} // namespace pack_detail

template <pack_params P, std::uint32_t Tiles = 1, std::uint32_t SumRest = 0>
inline void pack_configure()
{
    using namespace pack_detail;
    if constexpr (P.src_layout != Layout::Tiled)
    {
        pack_configure_full<P, Tiles, SumRest>();
        held_base   = nullptr;
        held_mop    = nullptr;
        held_relu   = 0xffffffffu;
        held_l1_acc = 2;
    }
    else
    {
        static_assert(P.face_r_dim == 16, "pack: partial faces are not ported");
        static_assert(Tiles == 1 || (row_blockable(P) && Tiles <= max_row_tiles(P)), "pack: a blocked MOP needs a row-blockable plan");
        static_assert(P.num_faces == 1 || P.num_faces == 2 || P.num_faces == 4, "pack: 1, 2 or 4 faces");
        constexpr pack_params B = base_of(P);
        if (held_base != &base_tag<B>)
        {
            pack_configure_base<B>();
        }
        if (held_relu != relu_word(P))
        {
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
            hal::sync::mutex::acquire<hal::sync::Mutex::M0>();
            platform::rmw<platform::state_field<STACC_RELU_ApplyRelu_ADDR32, STACC_RELU_ApplyRelu_SHAMT, 0x3ffffcu>>(relu_word(P));
            hal::sync::mutex::release<hal::sync::Mutex::M0>();
            held_relu = relu_word(P);
        }
        constexpr std::uint32_t l1 = P.l1_acc == Toggle::On ? 1 : 0;
        if (held_l1_acc != l1)
        {
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
            set_l1_acc(l1);
        }
        if (SumRest == 0 && held_mop != &mop_tag<P.num_faces, Tiles, SumRest>) // the sum form issues its PACRs itself
        {
            if constexpr (SumRest > 1)
            {
                hal::mop::program(hal::mop::loop(SumRest, hal::mop::loop(16, pacr(ckernel::ADDR_MOD_0, 0)))
                                      .patch(hal::mop::last_inner, pacr(ckernel::ADDR_MOD_0, 1))
                                      .patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
            }
            else if constexpr (SumRest == 1)
            {
                hal::mop::program(
                    hal::mop::loop(1, hal::mop::loop(16, pacr(ckernel::ADDR_MOD_0, 0))).patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
            }
            else
            {
                hal::mop::program(hal::mop::loop(P.num_faces * Tiles, hal::mop::loop(P.face_r_dim >> 2, pacr(ckernel::ADDR_MOD_0, 0)))
                                      .patch(hal::mop::last_inner, pacr(ckernel::ADDR_MOD_2, 0))
                                      .patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
            }
            held_mop = &mop_tag<P.num_faces, Tiles, SumRest>;
        }
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::PAC, 15, 0x0)>();
        platform::issue<TT_OP_SETADCXY(0b100, 0, 0, 0, 0, 0b1011)>();
        platform::issue<TT_OP_SETADCZW(0b100, 0, 0, 0, 0, 0b1111)>();
    }
}
#endif

namespace pack_detail
{

// The packer reads Dest from this section offset (0 or half), the tile from the W counter.
inline __attribute__((always_inline)) void select_dest_half(const std::uint32_t half_row)
{
#if !defined(LLK2_ABL_DH) // timing ablation (wrong results possible): no packer drain before the Dest half switch
    hal::sync::wait::stall<hal::sync::StallTarget::Tdma | hal::sync::StallTarget::Scalar, hal::sync::StallCondition::PackerIdle>();
#endif
    gpr::set_lo<gpr::pack::dest_offset>(half_row);
    gpr::set_hi<gpr::pack::dest_offset>(0);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::dest_offset, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32>();
    platform::issue<TT_OP_DMANOP>();
    platform::issue<TT_OP_DMANOP>();
}

inline __attribute__((always_inline)) void pack_one(const std::uint32_t dest_tile, const std::uint32_t l1_word)
{
    platform::issue(TT_OP_SETADC(ckernel::p_setadc::PAC, ckernel::p_setadc::CH_0, ckernel::p_setadc::SET_W, dest_tile));
    gpr::set_lo<gpr::pack::output_addr>(l1_word);
    gpr::set_hi<gpr::pack::output_addr>(((1u << 31) | l1_word) >> 16);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::output_addr, THCON_SEC0_REG1_L1_Dest_addr_ADDR32>();
    gpr::set_hi<gpr::pack::output_addr>(l1_word >> 16);
    platform::issue<TT_OP_DMANOP>();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    platform::issue<TT_OP_SETADCZW(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0101)>();
}

} // namespace pack_detail

// A rows x cols block of tiles. src_row: Dest row of the first source tile (sources follow src_tile_rows
// apart, row-major). dst_byte: L1 byte address of the first destination tile; destination tile rows are
// dst_row_step tiles apart. l1_acc: the run-time switch when P.l1_acc is Runtime. Tiles: what the configured MOP
// packs per run (pack_configure<P, Tiles>): Tiles > 1 packs each row with one run.
template <pack_params P, std::uint32_t Tiles = 1, std::uint32_t SumRest = 0, class Rows, class Cols>
inline __attribute__((always_inline)) void pack_execute(
    const std::uint32_t src_row, const std::uint32_t dst_byte, const Rows rows, const Cols cols, const bool l1_acc = false)
{
    static_assert(platform::dest_half_rows == 512, "pack: Dest halves of 512 rows");
    if constexpr (P.l1_acc == Toggle::Runtime)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
        pack_detail::set_l1_acc(l1_acc ? 1 : 0);
    }
    pack_detail::select_dest_half(src_row & platform::dest_half_rows);
    if constexpr (P.src_layout == Layout::DestStrided)
    {
        // The whole chunk in one MOP from the section's start; the replay moves the L1 address on per tile.
        const std::uint32_t l1_word = platform::l1_word_address(dst_byte);
        platform::issue<TT_OP_SETADCXY(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0011)>();
        gpr::set_lo<gpr::pack::output_addr>(l1_word);
        gpr::set_hi<gpr::pack::output_addr>(((1u << 31) | l1_word) >> 16);
        hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
        platform::wrcfg<gpr::pack::output_addr, THCON_SEC0_REG1_L1_Dest_addr_ADDR32>();
        gpr::set_hi<gpr::pack::output_addr>(l1_word >> 16);
        platform::issue<TT_OP_DMANOP>();
        platform::issue<TT_OP_SETADCZW(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0011)>();
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        return;
    }
    const std::uint32_t first_tile = (src_row & (platform::dest_half_rows - 1)) / P.src_tile_rows;
    if constexpr (SumRest > 0)
    {
        // Sum form: the first tile's 16 PACRs here, then (with L1 accumulation on) one MOP run over the rest.
        const std::uint32_t l1_word = platform::l1_word_address(dst_byte);
        platform::issue(TT_OP_SETADC(ckernel::p_setadc::PAC, ckernel::p_setadc::CH_0, ckernel::p_setadc::SET_W, first_tile));
        gpr::set_lo<gpr::pack::output_addr>(l1_word);
        gpr::set_hi<gpr::pack::output_addr>(((1u << 31) | l1_word) >> 16);
        hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
        platform::wrcfg<gpr::pack::output_addr, THCON_SEC0_REG1_L1_Dest_addr_ADDR32>();
        gpr::set_hi<gpr::pack::output_addr>(l1_word >> 16);
        platform::issue<TT_OP_DMANOP>();
        for (std::uint32_t i = 0; i < 15; i++)
        {
            platform::issue<pack_detail::pacr(ckernel::ADDR_MOD_0, 0)>();
        }
        platform::issue<pack_detail::pacr(ckernel::ADDR_MOD_0, 1)>();
        if (!(P.l1_acc == Toggle::On || (P.l1_acc == Toggle::Runtime && l1_acc)))
        {
            // The packer held as well: the switch must not land before the first tile's PACRs are done.
            hal::sync::wait::stall<hal::sync::StallTarget::Config | hal::sync::StallTarget::Pack, hal::sync::StallCondition::PackerIdle>();
            pack_detail::set_l1_acc(1);
        }
#if defined(LLK2_PACK_KEEP_BASE)
        // The rest issued here, not by a MOP: the tiled packs' MOP stays programmed (the same PACRs as the sum MOP).
#pragma GCC unroll 1
        for (std::uint32_t t = 0; t < SumRest; t++)
        {
            for (std::uint32_t i = 0; i < 15; i++)
            {
                platform::issue<pack_detail::pacr(ckernel::ADDR_MOD_0, 0)>();
            }
            if (t + 1 < SumRest)
            {
                platform::issue<pack_detail::pacr(ckernel::ADDR_MOD_0, 1)>();
            }
            else
            {
                platform::issue<pack_detail::pacr(ckernel::ADDR_MOD_1, 1)>();
            }
        }
#else
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
#endif
        platform::issue<TT_OP_SETADCZW(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0101)>();
        return;
    }
    else if constexpr (Tiles > 1)
    {
        // One MOP run per row: the row's first source tile and L1 address; the MOP walks the rest. A dense block
        // configured as one run of all its tiles: one run.
        static_assert(
            is_ct_v<Cols> && (Cols::value == Tiles || (is_ct_v<Rows> && Rows::value * Cols::value == Tiles)),
            "pack: the blocked MOP is configured for the row width or the dense block");
        if constexpr (is_ct_v<Rows> && Rows::value > 1 && Rows::value * Cols::value == Tiles)
        {
            pack_detail::pack_one(first_tile + pack_detail::blocked_src_skew, platform::l1_word_address(dst_byte));
            return;
        }
        for (std::uint32_t r = 0; r < value(rows); r++)
        {
            pack_detail::pack_one(
                first_tile + r * Tiles + pack_detail::blocked_src_skew, platform::l1_word_address(dst_byte + r * P.dst_row_step * P.tile_bytes));
        }
        return;
    }
    else if constexpr (pack_detail::row_blockable(P) && !is_ct_v<Cols>)
    {
        // A run-time row width: the MOP's face count follows it (pack_configure programs it for one tile).
        const std::uint32_t n = value(cols);
        if (n >= 2 && n <= pack_detail::max_row_tiles(P))
        {
            hal::mop::update(hal::mop::outer_count(P.num_faces * n));
#if defined(LLK2_PACK_KEEP_BASE)
            pack_detail::held_mop = nullptr; // the MOP no longer has its configured shape
#endif
            for (std::uint32_t r = 0; r < value(rows); r++)
            {
                pack_detail::pack_one(
                    first_tile + r * n + pack_detail::blocked_src_skew, platform::l1_word_address(dst_byte + r * P.dst_row_step * P.tile_bytes));
            }
            return;
        }
    }
    bool accumulating              = P.l1_acc == Toggle::On || (P.l1_acc == Toggle::Runtime && l1_acc);
    std::uint32_t t                = 0;
    for (std::uint32_t r = 0; r < value(rows); r++)
    {
        for (std::uint32_t c = 0; c < value(cols); c++, t++)
        {
            const std::uint32_t dst_tile = P.sum_tiles ? 0 : r * P.dst_row_step + c;
            pack_detail::pack_one(first_tile + t, platform::l1_word_address(dst_byte + dst_tile * P.tile_bytes));
            if constexpr (P.sum_tiles)
            {
                if (!accumulating)
                {
                    // Every later tile adds to the first.
                    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
                    pack_detail::set_l1_acc(1);
                    accumulating = true;
                }
            }
        }
    }
}

namespace pack_detail
{

// Configured state (llk_lib/configured.h): one tag per plan. A Tiled plan whose execute leaves the packer as
// configure set it: sum_tiles switches L1 accumulation on mid-block, so only with a Runtime switch (set by every
// execute) is it cacheable. A DestRowPairs plan (tilize's result) packs tile by tile as a Tiled one, its program
// (MOP, replay, address modifiers) left as configure set it: cacheable too. DestStrided always configures (its
// execute moves the L1 address register the configure set).
// The tag also carries the MOP the configure programs (Tiles per run, the sum form's SumRest): a blocked (A2) or
// sum (B3) program is another configuration than the per-tile one.
template <pack_params P, std::uint32_t Tiles, std::uint32_t SumRest>
inline char configured_tag = 0;

// The tag's key: the plan without what only execute reads (the destination row step, the source tile stride), so
// plans that configure the packer alike share a tag.
constexpr pack_params configured_key(pack_params p)
{
    p.dst_row_step  = 0;
    p.src_tile_rows = 0;
    return p;
}

constexpr bool keeps_configuration(const pack_params& p)
{
    return (p.src_layout == Layout::Tiled || p.src_layout == Layout::DestRowPairs) && !(p.sum_tiles && p.l1_acc != Toggle::Runtime);
}

// A run-time row width of a row-blockable plan: execute sets the MOP's face count per call, so the MOP is not
// what configure left.
template <pack_params P, class Cols>
constexpr bool keeps_configuration_for()
{
    return keeps_configuration(P) && !(row_blockable(P) && !is_ct_v<Cols>);
}

// What a skipped configure still does: the counters from zero, as pack_configure ends.
inline __attribute__((always_inline)) void configured_counters_reset()
{
    platform::issue<TT_OP_SETADCXY(0b100, 0, 0, 0, 0, 0b1011)>();
    platform::issue<TT_OP_SETADCZW(0b100, 0, 0, 0, 0, 0b1111)>();
}

} // namespace pack_detail

// The configure step of the entry (llk::prepare_pack runs it alone): Rows, Cols are the call's count types, which
// set the MOP (A2 blocked rows, B3 sum form). Kept: the thread holds this configuration (configured.h, compile-time
// form): only the counter reset.
template <Thread On, Plan Pl, bool Kept = false, class Rows = ct<1>, class Cols = ct<1>>
inline __attribute__((always_inline)) void pack_prepare()
{
    if constexpr (runs_on<On>)
    {
        constexpr pack_params P     = pack_params_from(Pl);
        constexpr std::uint32_t mop = pack_detail::mop_tiles<P, Rows, Cols>();
        constexpr std::uint32_t sum = pack_detail::sum_mop_tiles<P, Rows, Cols>();
        constexpr bool keeps        = pack_detail::keeps_configuration_for<P, Cols>();
        if constexpr (Kept)
        {
            static_assert(keeps, "pack: a kept call needs a plan whose execute leaves its configuration");
            configured::check_kept(&pack_detail::configured_tag<pack_detail::configured_key(P), mop, sum>);
            pack_detail::configured_counters_reset();
        }
        else if constexpr (keeps)
        {
            configured::configure_or_keep<true>(
                &pack_detail::configured_tag<pack_detail::configured_key(P), mop, sum>,
                [&]() __attribute__((always_inline)) { pack_configure<P, mop, sum>(); },
                [&]() __attribute__((always_inline)) { pack_detail::configured_counters_reset(); });
        }
        else
        {
            pack_configure<P, mop, sum>();
        }
    }
}

// The entry: src_row is the Dest tensor's first row, dst_byte the L1 tensor's address.
template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void pack(const Counts& counts, const std::uint32_t src_row, const std::uint32_t dst_byte, const bool l1_acc = false)
{
    if constexpr (runs_on<On>)
    {
        using Rows                  = std::decay_t<decltype(counts.rows)>;
        using Cols                  = std::decay_t<decltype(counts.cols)>;
        constexpr pack_params P     = pack_params_from(Pl);
        constexpr std::uint32_t mop = pack_detail::mop_tiles<P, Rows, Cols>();
        constexpr std::uint32_t sum = pack_detail::sum_mop_tiles<P, Rows, Cols>();
        pack_prepare<On, Pl, Kept, Rows, Cols>();
        pack_execute<P, mop, sum>(src_row, dst_byte, counts.rows, counts.cols, l1_acc);
    }
}

} // namespace llk::llk_lib
