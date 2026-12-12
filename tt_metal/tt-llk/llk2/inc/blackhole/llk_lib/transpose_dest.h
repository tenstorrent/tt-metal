// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// transpose_dest (math half): each 32x32 tile of a Dest tensor transposed in place, through SrcB (MOVD2B,
// TRNSPSRCB, MOVB2D) with SrcA holding the face that is waiting for its place (MOVB2A, MOVA2D). The unpack half only
// marks SrcA and SrcB valid (unpack.h, a plan with no streams); math waits for that, moves, and releases both.
//
//   transpose_dest_params              the Dest mode, faces
//   transpose_dest_params_from(Plan)
//   transpose_dest_configure<P>()      Dest mode, address modifiers, the replay buffer and the MOP, Src zero flag
//   transpose_dest_execute<P>(row, n)  n tiles at Dest rows row, row + 64, ...
//
// The sequences are 1.0's (_llk_math_transpose_dest_<true, is_32bit>):
//   16-bit Dest: faces 0 and 3 go Dest -> SrcB -> transposed -> back to their own rows; face 1 waits in SrcA while
//                face 2 takes its rows, then face 1 goes to face 2's rows. One Template0 MOP run (count 2, mask
//                0b10) issues the whole tile from a 15-instruction replay.
//   32-bit Dest: the movers carry 16 bits (or Tf32's 19), so every datum moves as two halves. The low halves of
//                all faces are transposed into SrcA first (SrcA as Float16_b); then each face's high half
//                (SrcA as Tf32) goes back to its new place; then the low halves are written under it with
//                Fp32_enabled off and SrcA as Float32 (DEST_32B_LOW). Face 1 waits in SrcA as for 16 bits.
//                The SrcA format is set explicitly (implied format off) and put back at the end.
// Not ported: the inner-face-only form (1.0's transpose_of_faces = false, the 32-bit Dest materialization path;
// no traced kernel uses it).

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct transpose_dest_params
{
    bool dest_fp32          = false;
    std::uint32_t num_faces = 4;
};

constexpr transpose_dest_params transpose_dest_params_from(const Plan& p)
{
    return transpose_dest_params {p.math.dest_fp32, p.work.num_faces};
}

namespace transpose_dest_detail
{

using namespace ckernel;

inline constexpr std::uint32_t tile_rows = 64; // a 32x32 tile in Dest rows
inline constexpr std::uint32_t replay_at = 16; // math's half of the replay buffer (1.0's math::replay_buf_offset)

// SrcA and Dest counters back to 0 (the 32-bit sequence's last move of a tile).
inline constexpr platform::math_addr_mod clear_srca_dest = {.srca = {.clr = 1}, .dest = {.clr = 1}};

constexpr std::uint32_t neg(const int v)
{
    return static_cast<std::uint32_t>(v) & 0x3ff; // a 10-bit Dest offset
}

// The SrcA format the movers use while the implied format is off.
template <DataFormat F>
inline __attribute__((always_inline)) void srca_format()
{
    platform::rmw<LLK2_FIELD(ALU_FORMAT_SPEC_REG0_SrcA)>(platform::format_code(F));
}

inline __attribute__((always_inline)) void dest_fp32(const std::uint32_t on)
{
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_Fp32_enabled)>(on);
}

// ---- 16-bit Dest ----

// Replay slots 16..30: A-D (SrcB -> SrcA, dst += 16), E-M (Dest -> SrcB, transpose, SrcB -> Dest, dst += 16),
// N-O (SrcA -> Dest two faces up, dst -= 16 each).
inline __attribute__((always_inline)) void record_16b()
{
    hal::replay::record<hal::replay::BufferRange {replay_at, 15}>(
        []() __attribute__((always_inline))
        {
            platform::issue<TT_OP_MOVB2A(0, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 16)>();
            platform::issue<TT_OP_MOVB2A(4, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 20)>();
            platform::issue<TT_OP_MOVB2A(8, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 24)>();
            platform::issue<TT_OP_MOVB2A(12, ADDR_MOD_0, p_movb2a::MOV_4_ROWS, 28)>();

            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 28, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12)>();
            platform::issue<TT_OP_TRNSPSRCB>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 0)>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 4)>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 8)>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 28, ADDR_MOD_0, p_movb2d::MOV_4_ROWS, 12)>();

            platform::issue<TT_OP_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, neg(0 - 32))>();
            platform::issue<TT_OP_MOVA2D(p_mov::DEST_NORM, 8, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, neg(8 - 16))>();
        });
}

// Mask bit 0 clear: face 0 (E-M), face 1 into SrcA (E-I, A-D), face 2 up into face 1's rows (E-G, P, I-L).
// Mask bit 1 set: Q (face 2's last rows, dst += 32), face 3 (E-M) and face 1 from SrcA into face 2's rows (N-O).
inline __attribute__((always_inline)) void program_mop_16b()
{
    constexpr std::uint32_t face        = TT_OP_REPLAY(replay_at + 4, 9, 0, 0);                                     // E-M
    constexpr std::uint32_t to_srcb     = TT_OP_REPLAY(replay_at + 4, 5, 0, 0);                                     // E-I
    constexpr std::uint32_t srcb_to_a   = TT_OP_REPLAY(replay_at + 0, 7, 0, 0);                                     // A-G
    constexpr std::uint32_t last_d2b    = TT_OP_MOVD2B(p_mov::DEST_NORM, 28, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 12); // P, dst -= 16
    constexpr std::uint32_t b2d         = TT_OP_REPLAY(replay_at + 8, 4, 0, 0);                                     // I-L
    constexpr std::uint32_t last_b2d    = TT_OP_MOVB2D(p_mov::DEST_NORM, 28, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 12); // Q, dst += 32
    constexpr std::uint32_t face_then_a = TT_OP_REPLAY(replay_at + 4, 11, 0, 0);                                    // E-O
    hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(face, to_srcb, srcb_to_a, last_d2b, b2d), hal::mop::otherwise(last_b2d, face_then_a)));
}

// ---- 32-bit Dest ----

// Replay slots 16..31: the low halves of a face to SrcB, transposed, to SrcA (first three row groups), then its
// high halves to SrcB, transposed, to Dest (first three row groups). Each user finishes the fourth group itself.
inline __attribute__((always_inline)) void record_32b()
{
    hal::replay::record<hal::replay::BufferRange {replay_at, 16}>(
        []() __attribute__((always_inline))
        {
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_32B_LOW, 16, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_32B_LOW, 20, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_32B_LOW, 24, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_32B_LOW, 28, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12)>();
            platform::issue<TT_OP_TRNSPSRCB>();
            platform::issue<TT_OP_MOVB2A(0, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 16)>();
            platform::issue<TT_OP_MOVB2A(4, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 20)>();
            platform::issue<TT_OP_MOVB2A(8, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 24)>();

            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8)>();
            platform::issue<TT_OP_MOVD2B(p_mov::DEST_NORM, 28, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12)>();
            platform::issue<TT_OP_TRNSPSRCB>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 0)>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 4)>();
            platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 8)>();
        });
}

// Four faces' low halves into SrcA rows 0, 16, 32, 48 (SrcA += 16, Dest += 16); the last clears both counters.
inline __attribute__((always_inline)) void program_mop_32b()
{
    constexpr std::uint32_t low_to_a  = TT_OP_REPLAY(replay_at, 8, 0, 0);
    constexpr std::uint32_t last_b2a  = TT_OP_MOVB2A(12, ADDR_MOD_2, p_movb2a::MOV_4_ROWS, 28);
    constexpr std::uint32_t last_face = TT_OP_MOVB2A(12, ADDR_MOD_3, p_movb2a::MOV_4_ROWS, 28);
    hal::mop::program(hal::mop::loop(4, hal::mop::loop(1, low_to_a, last_b2a)).patch(hal::mop::last_outer, last_face));
}

template <std::uint32_t Start, std::uint32_t Count>
inline __attribute__((always_inline)) void replay()
{
    hal::replay::run<hal::replay::BufferRange {replay_at + Start, Count}>();
}

// One 32-bit tile; Dest and Src counters at 0.
inline __attribute__((always_inline)) void tile_32b()
{
    platform::setc16<DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32>(1);

    // Every face's low halves, transposed, into SrcA.
    srca_format<DataFormat::Float16_b>();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    // Face 0's high halves back in place, then its low halves under them.
    srca_format<DataFormat::Tf32>();
    replay<8, 8>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 28, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 12)>();
    dest_fp32(0);
    srca_format<DataFormat::Float32>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 0, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 0)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 8, ADDR_MOD_0, p_mova2d::MOV_8_ROWS, 8)>(); // Dest = 16
    dest_fp32(1);

    // Face 1's high halves wait in SrcA rows 28..31 + the rows 16..27 the replay fills.
    srca_format<DataFormat::Tf32>();
    replay<8, 5>();
    replay<5, 3>();
    platform::issue<TT_OP_MOVB2A(12, ADDR_MOD_0, p_movb2a::MOV_4_ROWS, 28)>(); // Dest = 32

    // Face 2's high halves into face 1's rows.
    replay<8, 5>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, neg(-16 + 0))>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, neg(-16 + 4))>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, neg(-16 + 8))>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 28, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, neg(-16 + 12))>();

    // Face 1's high halves from SrcA into face 2's rows.
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 0)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_NORM, 8, ADDR_MOD_0, p_mova2d::MOV_8_ROWS, 8)>(); // Dest = 48

    // Face 3's high halves in place; counters back to 0.
    replay<8, 8>();
    platform::issue<TT_OP_MOVB2D(p_mov::DEST_NORM, 28, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 12)>();

    // The low halves of faces 1, 2, 3 under their high halves (1 and 2 swap places).
    dest_fp32(0);
    srca_format<DataFormat::Float32>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 16, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 32)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 24, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 40)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 32, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 16)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 40, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 24)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 48, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 48)>();
    platform::issue<TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 56, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 56)>();

    // Back to the implied SrcA format and the 32-bit Dest.
    platform::setc16<DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32>(0);
    dest_fp32(1);
}

} // namespace transpose_dest_detail

template <transpose_dest_params P>
inline void transpose_dest_configure()
{
    using namespace ckernel;
    static_assert(P.num_faces == 4, "transpose_dest: 32x32 tiles with 4 faces");
    math_configure_common<P.dest_fp32>();

    platform::set_math_addr_mod(ADDR_MOD_0, 0, 0, 16);
    platform::set_math_addr_mod(ADDR_MOD_1, 0, 0, 0);
    if constexpr (P.dest_fp32)
    {
        platform::set_math_addr_mod(ADDR_MOD_2, 16, 0, 16);
        platform::set_math_addr_mod<ADDR_MOD_3, transpose_dest_detail::clear_srca_dest>();
        transpose_dest_detail::record_32b();
        transpose_dest_detail::program_mop_32b();
    }
    else
    {
        platform::set_math_addr_mod(ADDR_MOD_2, 0, 0, -16);
        platform::set_math_addr_mod(ADDR_MOD_3, 0, 0, 32);
        transpose_dest_detail::record_16b();
        transpose_dest_detail::program_mop_16b();
    }

    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);

    // The movers would substitute zero for any datum with a zero low byte (bf16 0x4400 = 768.0): keep Src as it is.
    math_src_zero_flag(1);
}

// One tile at Dest row `row`.
template <transpose_dest_params P>
inline __attribute__((always_inline)) void transpose_dest_one(const std::uint32_t row)
{
    using namespace ckernel;
    math_dest_row(row);
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)>();

    // MOVB2A and MOVD2B do not wait for their Src bank themselves: wait for the unpacker's valids (and an idle FPU).
    hal::sync::wait::stall<
        hal::sync::StallTarget::Math,
        hal::sync::StallCondition::SfpuIdle | hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SrcAValid |
            hal::sync::StallCondition::SrcBValid>();

    if constexpr (P.dest_fp32)
    {
        transpose_dest_detail::tile_32b();
    }
    else
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<2, 0b10>();
    }

    // Both Src banks back to the unpacker.
    platform::issue<TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD)>();
}

template <transpose_dest_params P, class Count>
inline __attribute__((always_inline)) void transpose_dest_execute(const std::uint32_t row, const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        transpose_dest_one<P>(row + i * transpose_dest_detail::tile_rows);
    }
}

// The entry: rows x cols tiles of Dest from row `row` on, each transposed in place.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void transpose_dest(const Counts& counts, const std::uint32_t row)
{
    if constexpr (runs_on<On>)
    {
        constexpr transpose_dest_params P = transpose_dest_params_from(Pl);
        transpose_dest_configure<P>();
        transpose_dest_execute<P>(row, value(counts.rows) * value(counts.cols));
    }
}

} // namespace llk::llk_lib
