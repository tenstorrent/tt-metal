// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// pack: Dest tiles -> L1, tile by tile, in the packer's formats, with relu and L1 accumulation.
//
//   pack_params              formats, faces, tile size, relu, l1_acc (Off/On/Runtime), sum_tiles, steps
//   pack_params_from(Plan)   the Plan's pack part
//   pack_configure<P>()      waits for the packer, then strides, formats, relu, L1 accumulation, counters, tile
//                            header, address modifiers and the MOP (one tile per run)
//   pack_execute<P>(...)     every tile of a rows x cols block: Dest offset and W counter from the source row,
//                            L1 address from the block's base and tile-row step. sum_tiles: every tile into one.

#include <cstdint>

#include "hal/mop.h"
#include "hal/sync.h"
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
        p.pack.src_tile_rows};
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

inline __attribute__((always_inline)) void set_l1_acc(const std::uint32_t on)
{
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Pack_L1_Acc)>(on);
#if !defined(TT_METAL_TTSIM) // ttsim does not model PACK_GLOBAL_CFG_CTL
    platform::rmw<LLK2_FIELD(PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain)>(on);
#endif
}

} // namespace pack_detail

template <pack_params P>
inline void pack_configure()
{
    using namespace pack_detail;
    static_assert(P.face_r_dim == 16, "pack: partial faces are not ported");
    static_assert(P.num_faces == 1 || P.num_faces == 2 || P.num_faces == 4, "pack: 1, 2 or 4 faces");

    // Nothing of an earlier pack may still read the config being changed.
    hal::sync::wait::stall<hal::sync::StallTarget::Pack, hal::sync::StallCondition::PackerIdle>();
    hal::sync::wait::thread_idle();

    // Source strides: row, face, tile.
    constexpr std::uint32_t x = platform::datum_step_bytes(P.in_format);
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

    // Source walk: 4 rows per PACR; next face; next tile.
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 4, 0, 0, 0);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_1, 0, 1, 0, 1);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_2, 0, 1, 1, 0);
    hal::mop::program(hal::mop::loop(P.num_faces, hal::mop::loop(P.face_r_dim >> 2, pacr(ckernel::ADDR_MOD_0, 0)))
                          .patch(hal::mop::last_inner, pacr(ckernel::ADDR_MOD_2, 0))
                          .patch(hal::mop::last_outer, pacr(ckernel::ADDR_MOD_1, 1)));
    platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::PAC, 15, 0x0)>();

    // Counters from zero.
    platform::issue<TT_OP_SETADCXY(0b100, 0, 0, 0, 0, 0b1011)>();
    platform::issue<TT_OP_SETADCZW(0b100, 0, 0, 0, 0, 0b1111)>();
}

namespace pack_detail
{

// The packer reads Dest from this section offset (0 or half), the tile from the W counter.
inline __attribute__((always_inline)) void select_dest_half(const std::uint32_t half_row)
{
    hal::sync::wait::stall<hal::sync::StallTarget::Tdma | hal::sync::StallTarget::Scalar, hal::sync::StallCondition::PackerIdle>();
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
// dst_row_step tiles apart. l1_acc: the run-time switch when P.l1_acc is Runtime.
template <pack_params P, class Rows, class Cols>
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
    const std::uint32_t first_tile = (src_row & (platform::dest_half_rows - 1)) / P.src_tile_rows;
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

// The entry: src_row is the Dest tensor's first row, dst_byte the L1 tensor's address.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void pack(const Counts& counts, const std::uint32_t src_row, const std::uint32_t dst_byte, const bool l1_acc = false)
{
    if constexpr (runs_on<On>)
    {
        constexpr pack_params P = pack_params_from(Pl);
        pack_configure<P>();
        pack_execute<P>(src_row, dst_byte, counts.rows, counts.cols, l1_acc);
    }
}

} // namespace llk::llk_lib
