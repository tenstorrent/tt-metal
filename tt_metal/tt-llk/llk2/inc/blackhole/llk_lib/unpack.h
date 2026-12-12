// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// unpack: L1 tiles -> SrcA (and SrcB), or straight to Dest. The unpack half of every op that reads L1.
//
//   unpack_params              the two streams (A: unpacker 0, to SrcA or Dest; B: unpacker 1, to SrcB), or none
//   unpack_params_from(Plan)   the Plan's in0/in1, each on the unpacker its register needs
//   unpack_configure<P>()      both unpackers' formats, descriptors, strides, counters and the MOP; resets the
//                              config context. Waits for in-flight unpacks first (no context may be in use).
//   unpack_execute<P>(...)     per tile: an L1 address per stream, one config context per tile (two in flight)
//   unpack<On, Pl>(...)        the entry: on the unpack thread, configure then execute
//
// Unpacker 1 is configured even with no B stream, with A's formats, as 1.0's hw startup does for a unary op; in
// the A-only MOP it only sets SrcB valid (zeroed) so math's SrcA+SrcB instructions can run. A lone SrcB stream (a
// broadcast) configures unpacker 0 with B's formats likewise.
//
// A transposed SrcA stream: haloize transposes inside each face, and the Z walk reads faces 0, 2, 1, 3 (1.0's
// transpose_of_faces). A lone SrcB broadcast reads only the faces math spreads (1.0's unpack_A with a BroadcastType).
//
// Broadcast of stream B next to a SrcA stream (1.0's unpack_AB<BroadcastType> MOPs): None reads one B face per A
// face; Row reads B's top row of faces again for every row of A faces; Col reads B's first face of a face row once
// per row of A faces; Scalar reads B's first face once per tile. Math picks row 0, column 0 or datum [0, 0] out of
// SrcB.
//
// The walk: runs x tiles_per_run tiles, each stream stepping per_tile tiles per tile and per_run tiles per run
// (the Resolver's steps, here in L1 bytes); one step (steps > 1 is matmul's, not ported here).
//
// Straight to Dest (32-bit formats with a 32-bit Dest): unpacker 0 writes Dest at the row math sends through the
// mailbox once its Dest section is reserved and math is idle; it posts unpack_to_dest_sync when the tile is in.

#include <cstdint>

#include "hal/mop.h"
#include "hal/sync.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/gpr_map.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/limits.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct unpack_stream
{
    Where to                 = Where::None;
    DataFormat reads         = DataFormat::Invalid;
    DataFormat writes        = DataFormat::Invalid;
    std::uint32_t face_r_dim = 16;
    std::uint32_t num_faces  = 4;
    std::uint32_t tile_bytes = 0;
    Broadcast broadcast      = Broadcast::None; // SrcB only: the faces a broadcast reads (math spreads them)
    bool transpose_faces     = false;           // SrcA only: each face transposed inside itself (haloize)
    bool swap_faces          = false;           // SrcA only: faces in the order 0, 2, 1, 3
    std::uint32_t tile_step  = 0;               // L1 bytes from one tile of a run to the next
    std::uint32_t run_step   = 0;               // L1 bytes from one run to the next
};

struct unpack_params
{
    unpack_stream a;
    unpack_stream b;
};

constexpr unpack_stream unpack_stream_from(const UnpackPlan& u)
{
    return unpack_stream {
        u.to,
        u.reads,
        u.writes,
        u.face_r_dim,
        u.num_faces,
        u.tile_bytes,
        u.broadcast,
        u.transpose_faces,
        u.swap_faces,
        u.per_tile * u.tile_bytes,
        u.per_run * u.tile_bytes};
}

// Unpacker 0 takes the stream going to SrcA or Dest, unpacker 1 the one going to SrcB, whatever their slot.
constexpr bool in0_on_unpacker_b(const Plan& p)
{
    return p.in0.to == Where::SrcB;
}

constexpr unpack_params unpack_params_from(const Plan& p)
{
    return in0_on_unpacker_b(p) ? unpack_params {unpack_stream_from(p.in1), unpack_stream_from(p.in0)}
                                : unpack_params {unpack_stream_from(p.in0), unpack_stream_from(p.in1)};
}

// The config context the next tile uses (0 or 1); per thread, reset by every configure.
inline std::uint32_t unpack_context = 0;

namespace unpack_detail
{

constexpr std::uint32_t face_datums = 256;

// Unpacker 1 copies A's formats when there is no B stream, unpacker 0 B's when there is no A stream.
constexpr unpack_stream b_side(const unpack_params& p)
{
    return p.b.to == Where::None ? p.a : p.b;
}

constexpr unpack_stream a_side(const unpack_params& p)
{
    return p.a.to == Where::None ? p.b : p.a;
}

constexpr std::uint32_t tile_descriptor_word0(const DataFormat in, const std::uint32_t x_dim)
{
    return platform::format_code(in) | (1u << 4) /* uncompressed */ | (x_dim << 16);
}

constexpr std::uint32_t tile_descriptor_word1(const std::uint32_t num_faces)
{
    return 1u /* y_dim */ | (num_faces << 16);
}

constexpr std::uint32_t config_word0(const DataFormat out)
{
    return platform::format_code(out) | (2u << 4) /* throttle_mode */;
}

constexpr std::uint32_t config_word1 = 0xfu | (0xfu << 16); // every context uncompressed

constexpr std::uint32_t z_stride(const DataFormat writes)
{
    return face_datums * platform::datum_step_bytes(writes);
}

// The FP8 E4M3 bit is shared by the unpacker and the packer of a section.
constexpr std::uint32_t lf8_4b_exp(const DataFormat f)
{
    return (static_cast<std::uint32_t>(f) & 0x1f) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3) ? 1 : 0;
}

constexpr bool to_dest(const unpack_params& p)
{
    return p.a.to == Where::Dest;
}

// One face to SrcA (Z += 1, context from the thread, set valid), then SrcB set valid and zeroed.
constexpr std::uint32_t unpack_srca     = TT_OP_UNPACR(ckernel::p_srcs::SrcA, 0b1, 0, 0, 0, 1, 1, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t unpack_srcb     = TT_OP_UNPACR(ckernel::p_srcs::SrcB, 0b1, 0, 0, 0, 1, 1, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t srcb_zero_valid = TT_OP_UNPACR_NOP(
    ckernel::p_srcs::SrcB, 0, 0, ckernel::p_unpacr_nop::SET_DVALID, 0, ckernel::p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, ckernel::p_unpacr_nop::UNP_ZEROSRC);
// A transposed tile's faces to SrcA: Z += 2 (faces 0, 2, then 1, 3), with SrcB set valid (zeroed) first.
constexpr std::uint32_t unpack_srca_z2 = TT_OP_UNPACR(ckernel::p_srcs::SrcA, 0b10, 0, 0, 0, 1, 1, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t srca_set_z_1   = TT_OP_SETADCZW(ckernel::p_setadc::UNP_A, 0, 0, 0, 1, 0b0001);
// Broadcasts read SrcB; SrcA is set valid (zeroed) where math's ELWADD reads it.
constexpr std::uint32_t srca_zero_valid = TT_OP_UNPACR_NOP(
    ckernel::p_srcs::SrcA, 0, 0, ckernel::p_unpacr_nop::SET_DVALID, 0, ckernel::p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, ckernel::p_unpacr_nop::UNP_ZEROSRC);
constexpr std::uint32_t unpack_srcb_z0 = TT_OP_UNPACR(ckernel::p_srcs::SrcB, 0b0, 0, 0, 0, 1, 1, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t srcb_set_z_2   = TT_OP_SETADCZW(ckernel::p_setadc::UNP_B, 0, 0, 0, 2, 0b0001);
constexpr std::uint32_t srcb_clear_z   = TT_OP_SETADCZW(ckernel::p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);
// One face to Dest: L1 and Dest Z both += 1, no valid bit.
constexpr std::uint32_t unpack_to_dest_op = TT_OP_UNPACR(ckernel::p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

} // namespace unpack_detail

template <unpack_params P>
inline void unpack_configure()
{
    using namespace unpack_detail;
    constexpr unpack_stream A = a_side(P);
    constexpr unpack_stream B = b_side(P);
    constexpr bool b_only     = P.a.to == Where::None;
    static_assert(
        P.a.to == Where::SrcA || P.a.to == Where::Dest || (b_only && P.b.broadcast != Broadcast::None),
        "unpack: stream A goes to SrcA or Dest (none only for a lone broadcast)");
    static_assert(P.b.to == Where::None || P.b.to == Where::SrcB, "unpack: stream B goes to SrcB");
    static_assert(P.a.broadcast == Broadcast::None, "unpack: only stream B broadcasts");
    static_assert(P.b.broadcast == Broadcast::None || (P.b.to == Where::SrcB && B.num_faces == 4), "unpack: a broadcast B needs 32x32 tiles");
    static_assert(!(A.swap_faces || A.transpose_faces) || (A.to == Where::SrcA && P.b.to == Where::None), "unpack: a transpose is a lone SrcA stream");
    static_assert(!A.swap_faces || A.num_faces == 4, "unpack: the face swap of a transpose needs 4 faces");
    static_assert(A.num_faces == 1 || A.num_faces == 2 || A.num_faces == 4, "unpack: 1, 2 or 4 faces");
    static_assert(A.face_r_dim == 16, "unpack: partial faces are not ported");

    // No context may be in flight while the config changes (the MMIO stores below race the unpackers otherwise).
    while (hal::sync::semaphore::read<sem::unpack_sync>() > 0)
    {
    }

    // Address counters: X/Y of both channels, then Z/W.
    platform::issue<TT_OP_SETADCXY(0b011, 0, 0, 0, 0, 0b1011)>();
    platform::issue<TT_OP_SETADCZW(0b011, 0, 0, 0, 0, 0b1111)>();

    // Channel-1 (register side) strides: one face per Z step, one row per Y step.
    platform::store_word<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>(z_stride(A.writes) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT);
    platform::store_word<UNP1_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>(z_stride(B.writes) << UNP1_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT);
    platform::rmw<LLK2_FIELD(UNP0_ADDR_CTRL_XY_REG_1_Ystride)>(16 * platform::datum_step_bytes(A.writes));

    // Fields shared with math (signedness, stochastic rounding off) and the FP8 bits, under the RMW mutex.
    hal::sync::mutex::acquire<hal::sync::Mutex::M0>();
    platform::rmw<platform::state_field<ALU_ROUNDING_MODE_Fpu_srnd_en_ADDR32, 0, 0x7>>(0);
    platform::rmw<platform::state_field<ALU_FORMAT_SPEC_REG0_SrcAUnsigned_ADDR32, ALU_FORMAT_SPEC_REG0_SrcAUnsigned_SHAMT, 0x3u << 15>>(
        (A.reads == DataFormat::UInt8 ? 1u : 0u) | (B.reads == DataFormat::UInt8 ? 2u : 0u));
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG1_Unp_LF8_4b_exp)>(lf8_4b_exp(A.reads));
    platform::rmw<LLK2_FIELD(THCON_SEC1_REG1_Unp_LF8_4b_exp)>(lf8_4b_exp(B.reads));
    hal::sync::mutex::release<hal::sync::Mutex::M0>();

    // Tile descriptors: unpacker 0's X size comes from the per-context X dim below.
    platform::store_word<THCON_SEC0_REG0_TileDescriptor_ADDR32>(tile_descriptor_word0(A.reads, 0));
    platform::store_word<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1>(tile_descriptor_word1(A.num_faces));
    platform::store_word<THCON_SEC1_REG0_TileDescriptor_ADDR32>(tile_descriptor_word0(B.reads, B.face_r_dim * 16));
    platform::store_word<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1>(tile_descriptor_word1(B.num_faces));

    // Unpacker configs: register formats.
    platform::store_word<THCON_SEC0_REG2_Out_data_format_ADDR32>(config_word0(A.writes));
    platform::store_word<THCON_SEC0_REG2_Out_data_format_ADDR32 + 1>(config_word1);
    platform::store_word<THCON_SEC1_REG2_Out_data_format_ADDR32>(config_word0(B.writes));
    platform::store_word<THCON_SEC1_REG2_Out_data_format_ADDR32 + 1>(config_word1);

    // Register-side base for both contexts (Dest base when writing Dest is set per tile), per-context face size.
    platform::store_word<THCON_SEC0_REG5_Dest_cntx0_address_ADDR32>((4 * 16) | ((4 * 16) << 16));
    platform::store_word<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32>((A.face_r_dim * 16) | ((A.face_r_dim * 16) << 16));

    // Partial-face X sizes some ops load; kept as 1.0 keeps them.
    gpr::set<gpr::unpack::face_dim_8x16>((face_datums / 2) | ((face_datums / 2) << 16));
    gpr::set<gpr::unpack::face_dim_4x16>((face_datums / 4) | ((face_datums / 4) << 16));
    gpr::set<gpr::unpack::face_dim_2x16>((face_datums / 8) | ((face_datums / 8) << 16));
    gpr::set<gpr::unpack::face_dim_1x16>((face_datums / 16) | ((face_datums / 16) << 16));

    platform::setc16<SRCA_SET_Base_ADDR32>(0x4);
    platform::store_word<UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr_ADDR32>(1u << UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr_SHAMT);

    // Config context 0.
    unpack_context = 0;
    platform::setc16<UNPACK_MISC_CFG_CfgContextOffset_0_ADDR32>(0);

    // Transpose inside each face (or not); the X end of a face row.
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Haloize_mode)>(A.transpose_faces ? 1 : 0);
    if constexpr (b_only)
    {
        // A lone broadcast, as 1.0's unpack_A with a BroadcastType: Row reads faces 0, 1, 0, 1; Col faces 0 and 2
        // (SrcA set valid for the adder); Scalar face 0 (SrcA set valid).
        static_assert(B.num_faces == 4 && B.face_r_dim == 16, "unpack: a broadcast reads 32x32 tiles");
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_B, B.face_r_dim * 16 - 1, 0x0)>();
        if constexpr (B.broadcast == Broadcast::Row)
        {
            hal::mop::program(hal::mop::loop(2, hal::mop::loop(2, unpack_srcb), srcb_clear_z));
        }
        else if constexpr (B.broadcast == Broadcast::Col)
        {
            hal::mop::program(hal::mop::loop(1, srca_zero_valid, hal::mop::loop(1, unpack_srcb, srcb_set_z_2), unpack_srcb));
        }
        else
        {
            hal::mop::program(hal::mop::loop(1, srca_zero_valid, hal::mop::loop(1, unpack_srcb_z0)));
        }
    }
    else if constexpr (A.swap_faces)
    {
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_A, A.face_r_dim * 16 - 1, 0x0)>();
        hal::mop::program(hal::mop::loop(2, hal::mop::loop(2, srcb_zero_valid, unpack_srca_z2), srca_set_z_1));
    }
    else if constexpr (to_dest(P))
    {
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_A, A.face_r_dim * 16 - 1, 0x0)>();
        hal::mop::program(hal::mop::loop(A.num_faces, hal::mop::loop(1, unpack_to_dest_op)));
    }
    else if constexpr (P.b.to == Where::None)
    {
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_A, A.face_r_dim * 16 - 1, 0x0)>();
        hal::mop::program(hal::mop::loop(A.num_faces, unpack_srca, hal::mop::loop(1, srcb_zero_valid)));
    }
    else
    {
        static_assert(B.num_faces == A.num_faces && B.face_r_dim == A.face_r_dim, "unpack: A and B tiles of one shape");
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_AB, A.face_r_dim * 16 - 1, 0x0)>();
        constexpr std::uint32_t face_rows = 2; // rows of faces (and faces per row) of a 32x32 tile
        if constexpr (B.broadcast == Broadcast::Row)
        {
            hal::mop::program(hal::mop::loop(face_rows, hal::mop::loop(face_rows, unpack_srcb, unpack_srca), srcb_clear_z));
        }
        else if constexpr (B.broadcast == Broadcast::Col)
        {
            hal::mop::program(hal::mop::loop(face_rows, unpack_srcb, hal::mop::loop(face_rows, unpack_srca), srcb_set_z_2));
        }
        else if constexpr (B.broadcast == Broadcast::Scalar)
        {
            hal::mop::program(hal::mop::loop(1, unpack_srcb, hal::mop::loop(A.num_faces, unpack_srca)));
        }
        else
        {
            hal::mop::program(hal::mop::loop(A.num_faces, hal::mop::loop(1, unpack_srca, unpack_srcb)));
        }
    }
}

namespace unpack_detail
{

// Unpacker 0 writes Dest at row `row` for this context; Z steps a whole face of 32-bit datums.
template <DataFormat Writes>
inline __attribute__((always_inline)) void point_at_dest(const std::uint32_t row)
{
    const std::uint32_t dest_word = 16 * (4 + row);
    platform::setc16<SRCA_SET_Base_ADDR32>(0x0);
    gpr::set_lo<gpr::unpack::tmp_lo>(z_stride(Writes) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT);
    platform::wrcfg<gpr::unpack::tmp_lo, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>();
    if (unpack_context == 0)
    {
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Unpack_if_sel_cntx0)>(1);
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG5_Dest_cntx0_address)>(dest_word);
    }
    else
    {
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Unpack_if_sel_cntx1)>(1);
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG5_Dest_cntx1_address)>(dest_word);
    }
}

// The tile is in Dest: tell math, then point unpacker 0 back at SrcA.
template <DataFormat Writes>
inline __attribute__((always_inline)) void dest_tile_done()
{
    hal::sync::wait::stall<hal::sync::StallTarget::Sync, hal::sync::StallCondition::Unpacker0Idle>();
    hal::sync::semaphore::post<sem::unpack_to_dest_sync>();
    gpr::set_lo<gpr::unpack::tmp_lo>(z_stride(Writes) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT);
    platform::wrcfg<gpr::unpack::tmp_lo, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>();
    if (unpack_context == 0)
    {
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Unpack_if_sel_cntx0)>(0);
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG5_Dest_cntx0_address)>(4 * 16);
    }
    else
    {
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Unpack_if_sel_cntx1)>(0);
        platform::rmw<LLK2_FIELD(THCON_SEC0_REG5_Dest_cntx1_address)>(4 * 16);
    }
    platform::setc16<SRCA_SET_Base_ADDR32>(0x4);
}

} // namespace unpack_detail

// One tile per stream. a_byte / b_byte: the tiles' L1 byte addresses. For a Dest stream the row is taken from math.
template <unpack_params P>
inline __attribute__((always_inline)) void unpack_tile(const std::uint32_t a_byte, const std::uint32_t b_byte)
{
    using namespace unpack_detail;

    platform::issue<TT_OP_SETADCZW(0b011, 0, 0, 0, 0, 0b1111)>();

    // A free config context (at most two in flight).
    while (hal::sync::semaphore::read<sem::unpack_sync>() >= 2)
    {
    }
    if (unpack_context == 0)
    {
        if constexpr (P.a.to != Where::None)
        {
            platform::store_word<THCON_SEC0_REG3_Base_address_ADDR32>(platform::l1_word_address(a_byte));
        }
        if constexpr (P.b.to != Where::None)
        {
            platform::store_word<THCON_SEC1_REG3_Base_address_ADDR32>(platform::l1_word_address(b_byte));
        }
    }
    else
    {
        if constexpr (P.a.to != Where::None)
        {
            platform::store_word<THCON_SEC0_REG3_Base_cntx1_address_ADDR32>(platform::l1_word_address(a_byte));
        }
        if constexpr (P.b.to != Where::None)
        {
            platform::store_word<THCON_SEC1_REG3_Base_cntx1_address_ADDR32>(platform::l1_word_address(b_byte));
        }
    }
    hal::sync::semaphore::post<hal::sync::Access::MMIO, sem::unpack_sync>();

    if constexpr (to_dest(P))
    {
        point_at_dest<P.a.writes>(hal::sync::mailbox::read<hal::sync::Riscv::Math>());
        hal::sync::wait::semaphore<hal::sync::StallTarget::Unpack, hal::sync::SemaphoreCondition::WhileMaximum, sem::unpack_to_dest_sync>();
    }

    // The MMIO stores above land before the unpacker reads them.
    hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::RiscvAccessProcessed>();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    if constexpr (to_dest(P))
    {
        dest_tile_done<P.a.writes>();
    }

    hal::sync::semaphore::get<sem::unpack_sync>();
    unpack_context ^= 1;
    platform::setc16<UNPACK_MISC_CFG_CfgContextOffset_0_ADDR32>(unpack_context == 0 ? 0x0000 : 0x0101);
}

// n tiles: stream A from a_byte stepping a_step bytes, stream B likewise.
template <unpack_params P, class Count>
inline __attribute__((always_inline)) void unpack_execute(
    const std::uint32_t a_byte, const std::uint32_t a_step, const std::uint32_t b_byte, const std::uint32_t b_step, const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        unpack_tile<P>(a_byte + i * a_step, b_byte + i * b_step);
    }
}

// How many times a walk loop runs: its Work count, read from the call's counts (ct or rt), or the plan's number.
template <WorkCount W, std::uint32_t Fixed, class Counts>
inline __attribute__((always_inline)) auto walk_count(const Counts& counts)
{
    if constexpr (W == WorkCount::Rows)
    {
        return counts.rows;
    }
    else if constexpr (W == WorkCount::Cols)
    {
        return counts.cols;
    }
    else if constexpr (W == WorkCount::K)
    {
        return counts.k;
    }
    else if constexpr (W == WorkCount::RowsTimesCols)
    {
        return value(counts.rows) * value(counts.cols);
    }
    else
    {
        return ct<Fixed> {};
    }
}

// The entry: every tile of the walk, runs x tiles_per_run. in0_byte, in1_byte: the first tiles' L1 byte addresses of
// in0 and in1 (each goes to the unpacker its register needs).
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void unpack(const Counts& counts, const std::uint32_t in0_byte, const std::uint32_t in1_byte = 0)
{
    if constexpr (runs_on<On>)
    {
        static_assert(Pl.walk.steps == 1 && Pl.walk.held == Where::None, "unpack: only one-step walks with nothing held are ported");
        constexpr unpack_params P = unpack_params_from(Pl);
        constexpr bool swapped    = in0_on_unpacker_b(Pl);
        unpack_configure<P>();
        const std::uint32_t a_byte = swapped ? in1_byte : in0_byte;
        const std::uint32_t b_byte = swapped ? in0_byte : in1_byte;
        const auto runs            = walk_count<Pl.walk.runs_of, Pl.walk.runs>(counts);
        const auto tiles           = walk_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts);
        for (std::uint32_t r = 0; r < value(runs); r++)
        {
            unpack_execute<P>(a_byte + r * P.a.run_step, P.a.tile_step, b_byte + r * P.b.run_step, P.b.tile_step, tiles);
        }
    }
}

} // namespace llk::llk_lib
