// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// untilize: Dest tiles -> row-major L1 rows (pack_untilize), and the op L1 tiles -> row-major L1 rows on all
// three threads (plain: copy + pack_untilize per tile row; fast: 2/3/4-tile chunks laid out for four-interface packs).
//
//   untilize_params                 pack's params, the tiles per Dest row block, the dst row stride, the fast chunk
//   untilize_params_from(Plan)
//   pack_untilize_configure<P>()    pack's formats and strides, then the strided-read walk: Z steps two faces, the
//                                   MOP packs one face row of every tile per outer step and moves L1 one dst row
//   pack_untilize_execute<P>(...)   rows x cols tiles from Dest into rows of L1 (1.0's _llk_pack_untilize_)
//   fast_*_configure/chunk          the fast plan's unpack MOP (a chunk's faces in one run), math placement
//                                   (bottom face pairs at row 128 + 32 t, top ones at 32 t) and strided pack
//   untilize<Pl>(counts, ...)       the op's entry, on every thread: per tile row (plain) or chunk (fast) a Dest
//                                   ring section, unpack, math, the math -> pack hand-off, pack, release
//
// The Dest address remap these strided reads need is on from math's first ring reserve (llk_lib/dest.h).

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_lib/copy.h"
#include "llk_lib/dest.h"
#include "llk_lib/math_common.h"
#include "llk_lib/pack.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/gpr_map.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/sync.h"
#include "llk_lib/thread.h"
#include "llk_lib/unpack.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct untilize_params
{
    pack_params pack;
    std::uint32_t cols      = 1; // tiles of one Dest row block (plain) or one dst tile row (fast)
    std::uint32_t row_bytes = 0; // L1 bytes from one dst row to the next
    std::uint32_t chunk     = 0; // 0: plain; else the fast plan's largest chunk
};

constexpr untilize_params untilize_params_from(const Plan& p)
{
    return untilize_params {pack_params_from(p), p.work.tile_cols, p.pack.dst_row_bytes, p.pack.untilize_chunk};
}

namespace untilize_detail
{

using namespace ckernel;

inline constexpr std::uint32_t replay_start = 16; // the pack thread's replay slots, as 1.0's packer::replay_buf_offset

constexpr std::uint32_t pacr_strided(const std::uint32_t addr_mod, const std::uint32_t intf, const std::uint32_t concat, const std::uint32_t last)
{
    return TT_OP_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_STRIDED_MODE,
        addr_mod,
        p_pacr::ADDR_CNT_CTXT_0,
        0,
        intf,
        0,
        concat,
        p_pacr::NO_CTXT_CTRL,
        0,
        last);
}

// The packer's L1 destination: a 16-byte word address, as pack_one writes it.
inline __attribute__((always_inline)) void set_l1_dest(const std::uint32_t l1_word)
{
    gpr::set_lo<gpr::pack::output_addr>(l1_word);
    gpr::set_hi<gpr::pack::output_addr>(((1u << 31) | l1_word) >> 16);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::output_addr, THCON_SEC0_REG1_L1_Dest_addr_ADDR32>();
    gpr::set_hi<gpr::pack::output_addr>(l1_word >> 16);
    platform::issue<TT_OP_DMANOP>();
}

// Source strides of the packer: Y one face row, Z and W as given in face rows.
template <std::uint32_t Bytes, std::uint32_t ZRows, std::uint32_t WRows>
inline __attribute__((always_inline)) void set_pack_strides()
{
    constexpr std::uint32_t y = 16 * Bytes;
    gpr::set<gpr::pack::tmp0>(y << PCK0_ADDR_CTRL_XY_REG_0_Ystride_SHAMT);
    gpr::set_lo<gpr::pack::tmp1>((ZRows * y) << PCK0_ADDR_CTRL_ZW_REG_0_Zstride_SHAMT);
    gpr::set_hi<gpr::pack::tmp1>(((WRows * y) << PCK0_ADDR_CTRL_ZW_REG_0_Wstride_SHAMT) >> 16);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::tmp0, PCK0_ADDR_CTRL_XY_REG_0_Xstride_ADDR32>();
    platform::wrcfg<gpr::pack::tmp1, PCK0_ADDR_CTRL_ZW_REG_0_Zstride_ADDR32>();
    platform::issue<TT_OP_NOP>();
}

} // namespace untilize_detail

// ---------------------------------------------------------------------------------------------------------------
// Plain: one strided pack of a block of tiles in Dest
// ---------------------------------------------------------------------------------------------------------------

template <untilize_params P>
inline void pack_untilize_configure()
{
    using namespace untilize_detail;
    static_assert(P.pack.num_faces == 4 && P.pack.face_r_dim == 16, "untilize: 32x32 tiles of 4 faces");
    static_assert(P.cols >= 1 && P.cols <= 8, "untilize: at most 8 tiles per Dest block (dense not ported)");
    pack_configure<P.pack>();

    // Z steps two faces (the two interfaces read faces f and f + 1, 16 rows apart), W one tile.
    set_pack_strides<platform::datum_step_bytes(P.pack.in_format), 32, 64>();

    // y stays on the face row inside the inner loop; the row-closing PACR steps it.
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_0, 0, 0, 0, 0);
    platform::set_pack_addr_mod(ckernel::ADDR_MOD_1, 1, 0, 0, 0);

    // The L1 step from one dst row to the next, added by CFGSHIFTMASK from this thread's scratch word.
    constexpr std::uint32_t row_words = P.row_bytes / 16;
    gpr::set_lo<ckernel::p_gpr_pack::OUTPUT_ADDR_OFFSET>(row_words & 0xffff);
    gpr::set_hi<ckernel::p_gpr_pack::OUTPUT_ADDR_OFFSET>(row_words >> 16);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<ckernel::p_gpr_pack::OUTPUT_ADDR_OFFSET, SCRATCH_SEC2_val_ADDR32>();
    platform::issue<TT_OP_NOP>();
    hal::replay::record<hal::replay::BufferRange {replay_start, 2}>(
        []() __attribute__((always_inline))
        {
            platform::issue<static_cast<std::uint32_t>(TT_OP_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32))>();
            platform::issue<TT_OP_NOP>();
        });

    // Per outer step (a face row): W back to the block's first tile, then per tile W += 1 and one PACR of two
    // face rows; the last PACR closes the dst row and steps y; then L1 moves one dst row.
    constexpr std::uint32_t pacr      = pacr_strided(ckernel::ADDR_MOD_0, p_pacr::TWO_INTFS_ACTIVE, 0, 0);
    constexpr std::uint32_t pacr_last = pacr_strided(ckernel::ADDR_MOD_1, p_pacr::TWO_INTFS_ACTIVE, 0, 1);
    hal::mop::program(hal::mop::loop(
                          P.pack.face_r_dim,
                          TT_OP_ADDRCRZW(p_setadc::PAC, 0, 0, 0, 0, 0b0010),
                          hal::mop::loop(P.cols, TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0), pacr),
                          TT_OP_REPLAY(replay_start, 2, 0, 0))
                          .patch(hal::mop::last_inner, pacr_last)
                          .patch(hal::mop::last_outer, pacr_last));
    platform::issue<TT_OP_SETADCXX(p_setadc::PAC, 15, 0x0)>();
}

// rows x P.cols tiles from Dest row src_row on, into dst rows from dst_byte on (32 dst rows per tile row).
template <untilize_params P, class Rows>
inline __attribute__((always_inline)) void pack_untilize_execute(const std::uint32_t src_row, const std::uint32_t dst_byte, const Rows rows)
{
    using namespace ckernel;
    pack_detail::select_dest_half(src_row & platform::dest_half_rows);
    const std::uint32_t first_tile = (src_row & (platform::dest_half_rows - 1)) / P.pack.src_tile_rows;
    for (std::uint32_t r = 0; r < value(rows); r++)
    {
        const std::uint32_t tile = first_tile + r * P.cols;
        untilize_detail::set_l1_dest(platform::l1_word_address(dst_byte + r * 32 * P.row_bytes));
        platform::issue<TT_OP_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001)>();
        // W one before the first tile; the MOP's start op restores it every face row (W_Cr).
        platform::issue(TT_OP_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, (15 + tile) & 0xf));
        platform::issue<TT_OP_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011)>();
        for (std::uint32_t half = 0; half < 2; half++)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            platform::issue<TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 0, 1)>();
            platform::issue<TT_OP_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0010)>();
        }
        platform::issue<TT_OP_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101)>();
        platform::issue(TT_OP_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, tile));
    }
}

// pack<{.untilize}>'s entry: src_row the Dest tensor's first row, dst_byte the row-major L1 tensor's address.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void pack_untilize(const Counts& counts, const std::uint32_t src_row, const std::uint32_t dst_byte)
{
    if constexpr (runs_on<On>)
    {
        constexpr untilize_params P = untilize_params_from(Pl);
        pack_untilize_configure<P>();
        pack_untilize_execute<P>(src_row, dst_byte, counts.rows);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fast: 2/3/4-tile chunks (1.0's fast_untilize)
// ---------------------------------------------------------------------------------------------------------------

// The chunk widths of a row: 4 while more than 5 remain, a 5-tile tail as 2 + 3.
constexpr std::uint32_t fast_unit(const std::uint32_t remaining)
{
    return remaining > 5 ? 4 : (remaining == 5 ? 2 : remaining);
}

namespace untilize_detail
{

// Dest rows of the fast layout: face pairs 0/1 of tile t at 128 + 32 t (packed with target offset 128), 2/3 at
// 32 t (offset 0). 1.0 names them the other way round; the numbers are its.
inline constexpr std::uint32_t fast_first_rows  = 128;
inline constexpr std::uint32_t fast_second_rows = 0;

template <bool DestFp32>
inline __attribute__((always_inline)) void fast_unpack_mop(const std::uint32_t unit)
{
    using namespace unpack_detail;
    if constexpr (DestFp32)
    {
        hal::mop::program(hal::mop::loop(unit * 4, hal::mop::loop(1, unpack_srca, srcb_zero_valid)));
    }
    else
    {
        hal::mop::program(hal::mop::loop(unit * 4, hal::mop::loop(1, unpack_srca)));
    }
}

template <bool DestFp32, std::uint32_t Row>
inline __attribute__((always_inline)) void fast_copy_face()
{
    using namespace ckernel;
    if constexpr (DestFp32)
    {
        platform::issue<TT_OP_ELWADD(0, p_elwise::DEST_ACCUM_DIS, p_elwise::SRCB_NO_BCAST, ADDR_MOD_5, Row)>();
        platform::issue<TT_OP_ELWADD(0, p_elwise::DEST_ACCUM_DIS, p_elwise::SRCB_NO_BCAST, ADDR_MOD_5, Row + 8)>();
        platform::issue<TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)>();
    }
    else
    {
        platform::issue<TT_OP_MOVA2D(0, 0, ADDR_MOD_4, p_mova2d::MOV_8_ROWS, Row)>();
        platform::issue<TT_OP_MOVA2D(0, 8, ADDR_MOD_4, p_mova2d::MOV_8_ROWS, Row + 8)>();
        platform::issue<TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_AB)>();
    }
}

// The unpacker delivers a tile's faces in order; faces 0, 1 go to the first rows, 2, 3 to the second.
template <bool DestFp32, std::uint32_t T>
inline __attribute__((always_inline)) void fast_copy_tile()
{
    fast_copy_face<DestFp32, fast_first_rows + 32 * T>();
    fast_copy_face<DestFp32, fast_first_rows + 32 * T + 16>();
    fast_copy_face<DestFp32, fast_second_rows + 32 * T>();
    fast_copy_face<DestFp32, fast_second_rows + 32 * T + 16>();
}

template <bool DestFp32, std::uint32_t Unit>
inline __attribute__((always_inline)) void fast_math_chunk(const std::uint32_t section_row)
{
    using namespace ckernel;
    math_dest_row(section_row);
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)>();
    fast_copy_tile<DestFp32, 0>();
    fast_copy_tile<DestFp32, 1>();
    if constexpr (Unit >= 3)
    {
        fast_copy_tile<DestFp32, 2>();
    }
    if constexpr (Unit >= 4)
    {
        fast_copy_tile<DestFp32, 3>();
    }
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D)>();
}

// One packer MOP run per face-row phase: 16 dst rows, each closed (row-strided output, Y of channel 1 steps one
// dst row). 2 tiles: one four-interface PACR per row; 3 or 4: two PACRs, the first concatenated with the second.
inline __attribute__((always_inline)) void fast_pack_mop(const std::uint32_t unit)
{
    using namespace ckernel;
    if (unit == 2)
    {
        hal::mop::program(hal::mop::loop(16, hal::mop::loop(1, pacr_strided(ADDR_MOD_1, p_pacr::ALL_INTF_ACTIVE, 0, 1))));
    }
    else
    {
        const std::uint32_t tail = unit == 3 ? p_pacr::TWO_INTFS_ACTIVE : p_pacr::ALL_INTF_ACTIVE;
        hal::mop::program(hal::mop::loop(16, hal::mop::loop(1, pacr_strided(ADDR_MOD_0, p_pacr::ALL_INTF_ACTIVE, 1, 0), pacr_strided(ADDR_MOD_1, tail, 0, 1))));
    }
}

inline __attribute__((always_inline)) void fast_reset_src_counters()
{
    platform::issue<TT_OP_SETADCXY(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0011)>();
    platform::issue<TT_OP_SETADCZW(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b0101)>();
}

inline __attribute__((always_inline)) void fast_reset_dst_row()
{
    platform::issue<TT_OP_SETADCXY(ckernel::p_setadc::PAC, 0, 0, 0, 0, 0b1000)>();
}

} // namespace untilize_detail

template <untilize_params P>
inline void fast_pack_configure()
{
    using namespace untilize_detail;
    static_assert(P.pack.num_faces == 4 && P.pack.face_r_dim == 16, "untilize: 32x32 tiles of 4 faces");
    static_assert(31 * (P.row_bytes / 16) < 256 * 1024 / 16, "untilize: rows too wide for the packer's carried row offset");
    pack_configure<P.pack>();
    // Y one face row, Z one 4-tile block of face rows (64 rows), W the second face-pair strip (128 rows).
    set_pack_strides<platform::datum_step_bytes(P.pack.in_format), 64, 128>();
    ckernel::addr_mod_pack_t {.z_src = {.incr = 1}}.set(ckernel::ADDR_MOD_0);
    ckernel::addr_mod_pack_t {.y_src = {.incr = 1}, .y_dst = {.incr = 1}, .z_src = {.clr = 1}}.set(ckernel::ADDR_MOD_1);
    fast_reset_src_counters();
    // Channel-1 Y stride: one dst row.
    gpr::set<gpr::pack::tmp0>(P.row_bytes << PCK0_ADDR_CTRL_XY_REG_1_Ystride_SHAMT);
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    platform::wrcfg<gpr::pack::tmp0, PCK0_ADDR_CTRL_XY_REG_1_Xstride_ADDR32>();
    platform::issue<TT_OP_NOP>();
    fast_reset_dst_row();
    platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::PAC, 15, 0x0)>();
}

// One chunk from the Dest section at section_row into dst rows from dst_byte on.
inline __attribute__((always_inline)) void fast_pack_chunk(const std::uint32_t section_row, const std::uint32_t dst_byte)
{
    using namespace untilize_detail;
    const std::uint32_t half = section_row & platform::dest_half_rows;
    untilize_detail::set_l1_dest(platform::l1_word_address(dst_byte));
    pack_detail::select_dest_half(half + fast_first_rows);
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    pack_detail::select_dest_half(half + fast_second_rows);
    fast_reset_src_counters();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    fast_reset_src_counters();
    fast_reset_dst_row();
    platform::issue<TT_OP_SETADC(ckernel::p_setadc::PAC, ckernel::p_setadc::CH_0, ckernel::p_setadc::SET_W, 0)>();
}

// ---------------------------------------------------------------------------------------------------------------
// The op
// ---------------------------------------------------------------------------------------------------------------

namespace untilize_detail
{

template <unpack_params U, Plan Pl>
inline __attribute__((always_inline)) void configure_all()
{
    constexpr untilize_params P = untilize_params_from(Pl);
    if constexpr (runs_on<Thread::Unpack>)
    {
        unpack_configure<U>();
        if constexpr (P.chunk != 0)
        {
            fast_unpack_mop<Pl.math.dest_fp32>(fast_unit(P.cols));
        }
    }
    if constexpr (runs_on<Thread::Math>)
    {
        if constexpr (P.chunk == 0)
        {
            copy_configure<copy_params_from(Pl)>();
        }
        else
        {
            // As 1.0's fast_untilize_init: fixed SrcA rows, Dest rows from the instruction (ELWADD steps SrcA by 8),
            // and the Src zero flag left at the compute default (zeros substituted).
            math_configure_common<Pl.math.dest_fp32>();
            platform::set_math_addr_mod(ckernel::ADDR_MOD_4, 0, 0, 0);
            platform::set_math_addr_mod(ckernel::ADDR_MOD_5, 8, 0, 0);
            platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
            platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
            math_src_zero_flag(0);
        }
    }
    if constexpr (runs_on<Thread::Pack>)
    {
        if constexpr (P.chunk == 0)
        {
            pack_untilize_configure<P>();
        }
        else
        {
            fast_pack_configure<P>();
            fast_pack_mop(fast_unit(P.cols));
        }
    }
}

// Math hands the Dest section to pack.
inline __attribute__((always_inline)) void math_to_pack()
{
    if constexpr (runs_on<Thread::Math>)
    {
        handoff_post<Thread::Math, Exu::Fpu>();
    }
    if constexpr (runs_on<Thread::Pack>)
    {
        handoff_take<Thread::Math>();
    }
}

template <unpack_params U, Plan Pl, std::uint32_t Unit>
inline __attribute__((always_inline)) void fast_chunk(const std::uint32_t src_byte, const std::uint32_t dst_byte, std::uint32_t& prev_unit)
{
    const std::uint32_t row = dest_ring_reserve();
    if constexpr (runs_on<Thread::Unpack>)
    {
        if (prev_unit != Unit)
        {
            fast_unpack_mop<Pl.math.dest_fp32>(Unit);
        }
        unpack_tile<U>(src_byte, 0);
    }
    if constexpr (runs_on<Thread::Math>)
    {
        fast_math_chunk<Pl.math.dest_fp32, Unit>((row / dest_section_rows) * dest_section_rows);
    }
    if constexpr (runs_on<Thread::Pack>)
    {
        if (prev_unit != Unit)
        {
            fast_pack_mop(Unit);
        }
    }
    prev_unit = Unit;
    math_to_pack();
    if constexpr (runs_on<Thread::Pack>)
    {
        fast_pack_chunk(row, dst_byte);
    }
    dest_ring_release(row);
}

} // namespace untilize_detail

// The entry, on every thread: src_byte the first src tile, dst_byte the first dst row. Each tile row of src goes
// through Dest (plain: one section; fast: one section per chunk) into 32 dst rows.
template <Plan Pl, class Counts>
inline __attribute__((always_inline)) void untilize(const Counts& counts, const std::uint32_t src_byte, const std::uint32_t dst_byte)
{
    if constexpr (on_device)
    {
        static_assert(Pl.walk.steps == 1 && Pl.walk.runs == 1, "untilize: one-run walks");
        constexpr untilize_params P = untilize_params_from(Pl);
        constexpr unpack_params U   = unpack_params_from(Pl);
        constexpr copy_params C     = copy_params_from(Pl);
        constexpr std::uint32_t tb  = U.a.tile_bytes;
        untilize_detail::configure_all<U, Pl>();
        std::uint32_t prev_unit = fast_unit(P.cols); // the chunk width the MOPs are programmed for
        for (std::uint32_t r = 0; r < value(counts.rows); r++)
        {
            const std::uint32_t src_row_byte = src_byte + r * P.cols * tb;
            const std::uint32_t dst_row_byte = dst_byte + r * 32 * P.row_bytes;
            if constexpr (P.chunk == 0)
            {
                const std::uint32_t row = dest_ring_reserve();
                if constexpr (runs_on<Thread::Unpack>)
                {
                    unpack_execute<U>(src_row_byte, tb, 0, 0, P.cols);
                }
                if constexpr (runs_on<Thread::Math>)
                {
                    copy_execute<C>(row, (row / dest_section_rows) * dest_section_rows, P.cols);
                }
                untilize_detail::math_to_pack();
                if constexpr (runs_on<Thread::Pack>)
                {
                    pack_untilize_execute<P>(row, dst_row_byte, ct<1> {});
                }
                dest_ring_release(row);
            }
            else
            {
                std::uint32_t done = 0;
                while (done < P.cols)
                {
                    const std::uint32_t unit = fast_unit(P.cols - done);
                    const std::uint32_t s    = src_row_byte + done * tb;
                    const std::uint32_t d    = dst_row_byte + done * 32 * datum_bits(P.pack.writes) / 8;
                    if (unit == 4)
                    {
                        untilize_detail::fast_chunk<U, Pl, 4>(s, d, prev_unit);
                    }
                    else if (unit == 3)
                    {
                        untilize_detail::fast_chunk<U, Pl, 3>(s, d, prev_unit);
                    }
                    else
                    {
                        untilize_detail::fast_chunk<U, Pl, 2>(s, d, prev_unit);
                    }
                    done += unit;
                }
            }
        }
    }
}

} // namespace llk::llk_lib
