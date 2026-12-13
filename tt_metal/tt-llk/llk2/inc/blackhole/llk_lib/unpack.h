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
//   unpack<On, Pl>(...)        the entry: on the unpack thread, configure then execute (a plan with no stream:
//                              only Src valid per tile, see unpack_src_valid_execute)
//
// Streams go by where they write, not by their in0/in1 slot: unpacker 0 (A) takes the operand going to SrcA or
// Dest, unpacker 1 (B) the one going to SrcB (matmul: in1 -> A, in0 -> B).
//
// Held walks (walk.held, matmul): steps { runs { the held tile once; tiles_per_run streamed tiles } }. Every tile
// is unpacked whole (one UNPACR, one Src bank per tile); a run uses one config context: the held stream's address
// and the first streamed address are written per run, and a replay steps the streamed address by its per_tile
// after each tile (RDCFG / ADDDMAREG / WRCFG in the unpacker's instruction order), one replay per context, run by
// a Template 0 MOP whose mask picks the context. The A stream's within-face transpose (transpose_faces) is the
// unpacker's Haloize mode.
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
// Walks without a held stream (eltwise binary): runs x tiles_per_run tiles, each stream stepping per_tile per tile
// and per_run per run (in0 and in1 differ under a broadcast); one step.
//
// Straight to Dest (32-bit formats with a 32-bit Dest): unpacker 0 writes Dest at the row math sends through the
// mailbox once its Dest section is reserved and math is idle; it posts unpack_to_dest_sync when the tile is in.

#include <cstdint>

#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_lib/configured.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/gpr_map.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/limits.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/work_counts.h"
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
    std::uint32_t per_tile   = 0;               // held walks: L1 bytes from one tile of a run to the next
    std::uint32_t per_run    = 0;               // ... from one run to the next
    std::uint32_t per_step   = 0;               // ... from one step to the next
};

struct unpack_params
{
    unpack_stream a;
    unpack_stream b;
    Where held = Where::None; // a held walk: the Src the held stream writes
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
        u.per_run * u.tile_bytes,
        u.per_step * u.tile_bytes};
}

// Unpacker 0 takes the stream going to SrcA or Dest, unpacker 1 the one going to SrcB, whatever their slot.
constexpr bool in0_on_unpacker_b(const Plan& p)
{
    return p.in0.to == Where::SrcB;
}

constexpr unpack_params unpack_params_from(const Plan& p)
{
    return in0_on_unpacker_b(p) ? unpack_params {unpack_stream_from(p.in1), unpack_stream_from(p.in0), p.walk.held}
                                : unpack_params {unpack_stream_from(p.in0), unpack_stream_from(p.in1), p.walk.held};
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

constexpr bool held_walk(const unpack_params& p)
{
    return p.held != Where::None;
}

// A held walk's streamed operand: the one not held.
constexpr unpack_stream streamed(const unpack_params& p)
{
    return p.held == Where::SrcB ? p.a : p.b;
}

// A whole tile into one Src bank: no address-counter step, set valid (1.0's matmul UNPACR).
constexpr std::uint32_t unpack_tile_op(const std::uint32_t src)
{
    return TT_OP_UNPACR(src, 0, 0, 0, 0, 1, 1, ckernel::p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

// The replay that unpacks one streamed tile of a held walk and steps that unpacker's base address (context
// register Addr) by gpr stream_step: in instruction order with the unpacker, so no RISC write races it.
template <std::uint32_t Src, std::uint32_t Addr>
inline __attribute__((always_inline)) void record_stream_step()
{
    platform::issue<unpack_tile_op(Src)>();
    platform::issue<TT_OP_RDCFG(gpr::unpack::tmp0, Addr)>();
    platform::issue<TT_OP_ADDDMAREG(0, gpr::unpack::tmp0, gpr::unpack::tmp0, gpr::unpack::stream_step)>();
    platform::issue<TT_OP_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::THCON)>();
    platform::issue<TT_OP_WRCFG(gpr::unpack::tmp0, 0, Addr)>();
    platform::issue<TT_OP_NOP>(); // WRCFG takes two cycles
}

inline constexpr std::uint32_t stream_step_len = 6;
inline constexpr hal::replay::BufferRange stream_step_ctx0 {0, stream_step_len};
inline constexpr hal::replay::BufferRange stream_step_ctx1 {stream_step_len, stream_step_len};
// The Template 0 MOP masks at most 16 iterations without its high mask word.
inline constexpr std::uint32_t max_streamed_tiles = 16;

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

// Configure, part 1: everything but the walk (the formats part): formats, descriptors, strides, the shared fields,
// the config context, the within-face transpose. Starts with forget() and the wait for in-flight contexts.
template <unpack_params P>
inline __attribute__((always_inline)) void unpack_configure_formats()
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
    static_assert(P.b.broadcast == Broadcast::None || !held_walk(P), "unpack: a broadcast in a held walk is not ported");
    static_assert(!A.swap_faces || (A.to == Where::SrcA && P.b.to == Where::None), "unpack: a face swap is a lone SrcA stream");
    static_assert(
        !A.transpose_faces || (A.to == Where::SrcA && (P.b.to == Where::None || held_walk(P))),
        "unpack: a within-face transpose is a lone SrcA stream or a held walk's SrcA stream (matmul)");
    static_assert(!A.swap_faces || A.num_faces == 4, "unpack: the face swap of a transpose needs 4 faces");
    static_assert(A.num_faces == 1 || A.num_faces == 2 || A.num_faces == 4, "unpack: 1, 2 or 4 faces");
    static_assert(A.face_r_dim == 16, "unpack: partial faces are not ported");
    configured::forget();

    // No context may be in flight while the config changes (the MMIO stores below race the unpackers otherwise).
#if !defined(LLK2_ABL_UD) // timing ablation (wrong results): no unpack drain before a configure
    while (hal::sync::semaphore::read<sem::unpack_sync>() > 0)
    {
    }
#endif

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

    // Transpose inside each face (or not); the X end of a face row (a whole tile for a held walk).
    platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Haloize_mode)>(A.transpose_faces ? 1 : 0);
}

// Configure, part 2: the walk: the X end of a face row (a whole tile for a held walk), the held walk's step and
// replays, the MOP. Needs no context in flight.
template <unpack_params P>
inline __attribute__((always_inline)) void unpack_configure_walk()
{
    using namespace unpack_detail;
    constexpr unpack_stream A = a_side(P);
    constexpr unpack_stream B = b_side(P);
    constexpr bool b_only     = P.a.to == Where::None;
    if constexpr (held_walk(P))
    {
        static_assert(P.b.to == Where::SrcB && (P.held == Where::SrcA || P.held == Where::SrcB), "unpack: a held walk streams SrcA and SrcB");
        static_assert(B.num_faces == A.num_faces && B.face_r_dim == A.face_r_dim, "unpack: A and B tiles of one shape");
        constexpr unpack_stream S = streamed(P);
        static_assert(S.per_tile % l1_word_bytes == 0, "unpack: a streamed step is whole 16-byte words");
        platform::issue<TT_OP_SETADCXX(ckernel::p_setadc::UNP_AB, A.num_faces * A.face_r_dim * 16 - 1, 0x0)>();
        gpr::set<gpr::unpack::stream_step>(S.per_tile / l1_word_bytes);
        constexpr std::uint32_t src   = P.held == Where::SrcB ? ckernel::p_srcs::SrcA : ckernel::p_srcs::SrcB;
        constexpr std::uint32_t base0 = P.held == Where::SrcB ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_address_ADDR32;
        constexpr std::uint32_t base1 = P.held == Where::SrcB ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32;
        hal::replay::record<stream_step_ctx0>([] __attribute__((always_inline)) { record_stream_step<src, base0>(); });
        hal::replay::record<stream_step_ctx1>([] __attribute__((always_inline)) { record_stream_step<src, base1>(); });
        hal::mop::program(hal::mop::foreach_mask_bit(
            hal::mop::if_clear(TT_OP_REPLAY(stream_step_ctx0.start, stream_step_ctx0.count, 0, 0)),
            hal::mop::otherwise(TT_OP_REPLAY(stream_step_ctx1.start, stream_step_ctx1.count, 0, 0))));
    }
    else if constexpr (b_only)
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

// The full configure: both parts. With LLK2_UNPACK_KEEP_BASE (below) the configure entry keeps the state in parts.
template <unpack_params P>
#if defined(LLK2_UNPACK_KEEP_BASE)
inline void unpack_configure_full()
#else
inline void unpack_configure()
#endif
{
    unpack_configure_formats<P>();
    unpack_configure_walk<P>();
}

#if defined(LLK2_UNPACK_KEEP_BASE)
// Kernel opt-in (spec experiment, A1 for the unpackers, the configured state in parts): the unpack thread keeps
// what its unpackers are configured for, in three parts:
//   base    formats, tile descriptors, strides, signedness, face sizes, Src write base: everything the full configure
//           stores through MMIO. Written (behind the unpack drain, with the config context reset) only when another
//           base is held: in a kernel whose operands share one base (SDPA: bf16 32x32 tiles) once per launch. With
//           it held there is no drain and the config contexts alternate on across ops.
//   haloize the within-face transpose, in the instruction stream (taken when an UNPACR starts), when it changes.
//   walk    the X end, streamed step, replays and MOP (unpack_configure_walk), when another walk is held.
// An unpack to Dest configures in full and forgets the state. Only for kernels whose unpack thread writes the
// unpackers' config through unpack() alone (the SDPA kernels). Kernel .bss is zeroed at every launch.
namespace unpack_detail
{
struct unpack_base
{
    DataFormat a_reads, a_writes, b_reads, b_writes;
    std::uint32_t a_faces, b_faces, a_face_rows, b_face_rows;
};

constexpr unpack_base base_of(const unpack_params& p)
{
    const unpack_stream A = a_side(p);
    const unpack_stream B = b_side(p);
    return unpack_base {A.reads, A.writes, B.reads, B.writes, A.num_faces, B.num_faces, A.face_r_dim, B.face_r_dim};
}

// The walk part's key: the plan without what the walk part does not read (the within-face transpose, steps
// between runs and steps; the streamed step is a GPR the walk part sets, kept in the key).
constexpr unpack_params walk_of(unpack_params p)
{
    p.a.transpose_faces = false;
    p.a.per_run         = 0;
    p.a.per_step        = 0;
    p.b.per_run         = 0;
    p.b.per_step        = 0;
    return p;
}

template <unpack_base B>
inline constexpr char base_tag = 0;
template <unpack_params W>
inline constexpr char walk_tag    = 0;
inline const char* held_base      = nullptr;
inline const char* held_walk_part = nullptr;
inline std::uint32_t held_haloize = 2;
} // namespace unpack_detail

template <unpack_params P>
inline void unpack_configure()
{
    using namespace unpack_detail;
    constexpr unpack_stream A = a_side(P);
    if constexpr (to_dest(P))
    {
        unpack_configure_full<P>();
        held_base      = nullptr;
        held_walk_part = nullptr;
        held_haloize   = 2;
    }
    else
    {
        constexpr unpack_base Bk  = base_of(P);
        constexpr unpack_params W = walk_of(P);
        if (held_base != &base_tag<Bk>)
        {
            unpack_configure_full<P>();
            held_base      = &base_tag<Bk>;
            held_walk_part = &walk_tag<W>;
            held_haloize   = A.transpose_faces ? 1 : 0;
            return;
        }
        platform::issue<TT_OP_SETADCXY(0b011, 0, 0, 0, 0, 0b1011)>();
        platform::issue<TT_OP_SETADCZW(0b011, 0, 0, 0, 0, 0b1111)>();
        if (held_haloize != (A.transpose_faces ? 1u : 0u))
        {
            platform::rmw<LLK2_FIELD(THCON_SEC0_REG2_Haloize_mode)>(A.transpose_faces ? 1 : 0);
            held_haloize = A.transpose_faces ? 1 : 0;
        }
        if (held_walk_part != &walk_tag<W>)
        {
            unpack_configure_walk<P>();
            held_walk_part = &walk_tag<W>;
        }
    }
}
#endif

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

// A plan with no stream (an op on Dest data that runs through Src, as transpose_dest): per tile, SrcB and SrcA are
// set valid (zeroed) once the unpackers are idle, so math's movers may use both banks. No config is touched.
constexpr bool src_valid_only(const unpack_params& p)
{
    return p.a.to == Where::None && p.b.to == Where::None;
}

template <class Count>
inline __attribute__((always_inline)) void unpack_src_valid_execute(const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::Unpacker0Idle | hal::sync::StallCondition::Unpacker1Idle>();
        platform::issue<unpack_detail::srcb_zero_valid>();
        platform::issue<unpack_detail::srca_zero_valid>();
    }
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

// One run of a held walk: the held tile, then n streamed tiles, in one config context. a_byte, b_byte: unpacker
// 0's and unpacker 1's first tile (the held one and the first streamed one).
template <unpack_params P, class Tiles>
inline __attribute__((always_inline)) void unpack_run(const std::uint32_t a_byte, const std::uint32_t b_byte, const Tiles n)
{
    using namespace unpack_detail;
    using T0 = hal::mop::Runner<hal::mop::MopTemplate::Template0>;

    while (hal::sync::semaphore::read<sem::unpack_sync>() >= 2)
    {
    }
    const std::uint32_t a_word = platform::l1_word_address(a_byte);
    const std::uint32_t b_word = platform::l1_word_address(b_byte);
    if (unpack_context == 0)
    {
        platform::store_word<THCON_SEC0_REG3_Base_address_ADDR32>(a_word);
        platform::store_word<THCON_SEC1_REG3_Base_address_ADDR32>(b_word);
    }
    else
    {
        platform::store_word<THCON_SEC0_REG3_Base_cntx1_address_ADDR32>(a_word);
        platform::store_word<THCON_SEC1_REG3_Base_cntx1_address_ADDR32>(b_word);
    }
    hal::sync::semaphore::post<hal::sync::Access::MMIO, sem::unpack_sync>();
    hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::RiscvAccessProcessed>();

    platform::issue<unpack_tile_op(P.held == Where::SrcB ? ckernel::p_srcs::SrcB : ckernel::p_srcs::SrcA)>();
    const std::uint32_t mask = unpack_context == 0 ? 0x0000 : 0xffff;
    if constexpr (is_ct_v<Tiles>)
    {
        T0::run_with_runtime_mask<Tiles::value>(mask);
    }
    else
    {
        LLK2_ASSERT(value(n) >= 1 && value(n) <= max_streamed_tiles, "unpack: 1 .. 16 streamed tiles per run");
        T0::run<hal::mop::MaskHigh::Preset>(value(n), mask);
    }

    hal::sync::semaphore::get<sem::unpack_sync>();
    unpack_context ^= 1;
    platform::setc16<UNPACK_MISC_CFG_CfgContextOffset_0_ADDR32>(unpack_context == 0 ? 0x0000 : 0x0101);
}

// Every run of a held walk. a_byte, b_byte: unpacker 0's and unpacker 1's first tiles.
template <unpack_params P, class Steps, class Runs, class Tiles>
inline __attribute__((always_inline)) void unpack_walk(
    const std::uint32_t a_byte, const std::uint32_t b_byte, const Steps steps, const Runs runs, const Tiles tiles)
{
    for (std::uint32_t s = 0; s < value(steps); s++)
    {
        for (std::uint32_t r = 0; r < value(runs); r++)
        {
            unpack_run<P>(a_byte + s * P.a.per_step + r * P.a.per_run, b_byte + s * P.b.per_step + r * P.b.per_run, tiles);
        }
    }
}

namespace unpack_detail
{

// Configured state (llk_lib/configured.h): one tag per plan. Every execute path restores what it changes (the
// Dest stream's per-tile switch and back, the held walk's per-run base addresses), and the config context just
// alternates on, so every plan with a stream is cacheable.
template <unpack_params P>
inline char configured_tag = 0;

// The tag's key: the plan without what only execute reads (the run and step strides; the per-tile stride except
// a held walk's streamed one, which configure loads into a GPR).
constexpr unpack_params configured_key(unpack_params p)
{
    p.a.per_run = p.a.per_step = p.b.per_run = p.b.per_step = 0;
    if (!held_walk(p))
    {
        p.a.per_tile = p.b.per_tile = 0;
    }
    return p;
}

// The first part's key: what unpack_configure_formats reads (the streams' destinations, formats, tile shapes and
// within-face transpose); a plan's tag for that part.
constexpr unpack_params configured_part_key(const unpack_params& p)
{
    const auto part = [](const unpack_stream& s)
    { return unpack_stream {s.to, s.reads, s.writes, s.face_r_dim, s.num_faces, s.tile_bytes, Broadcast::None, s.transpose_faces}; };
    return unpack_params {part(p.a), part(p.b), Where::None};
}

template <unpack_params P>
inline char configured_part_tag = 0;

// What a skipped configure still does: the address counters from zero (the config context goes on alternating).
inline __attribute__((always_inline)) void configured_counters_reset()
{
    platform::issue<TT_OP_SETADCXY(0b011, 0, 0, 0, 0, 0b1011)>();
    platform::issue<TT_OP_SETADCZW(0b011, 0, 0, 0, 0, 0b1111)>();
}

} // namespace unpack_detail

// The entry: every tile of the walk. in0_byte, in1_byte: the Plan's in0's and in1's first tiles (L1 byte
// addresses); each goes to the unpacker its stream writes through. Walks without a held stream: runs x tiles, per
// the streams' per_tile and per_run. Held walks: steps x runs x tiles, per the streams' steps.
// The configure step of the entry (llk::prepare_* runs it alone). Kept: the thread holds P's configuration
// (configured.h, compile-time form): only the counter resets.
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void unpack_prepare()
{
    if constexpr (runs_on<On>)
    {
        constexpr unpack_params P = unpack_params_from(Pl);
        if constexpr (src_valid_only(P))
        {
        }
        else if constexpr (Kept)
        {
            configured::check_kept(&unpack_detail::configured_tag<unpack_detail::configured_key(P)>);
            unpack_detail::configured_counters_reset();
        }
        else
        {
            configured::configure_or_keep_part(
                &unpack_detail::configured_tag<unpack_detail::configured_key(P)>,
                &unpack_detail::configured_part_tag<unpack_detail::configured_part_key(P)>,
                [&]() __attribute__((always_inline)) { unpack_configure<P>(); },
                [&]() __attribute__((always_inline))
                {
                    // The formats are this plan's: wait for in-flight contexts, counters from zero, the walk.
                    while (hal::sync::semaphore::read<sem::unpack_sync>() > 0)
                    {
                    }
                    unpack_detail::configured_counters_reset();
                    unpack_configure_walk<P>();
                },
                [&]() __attribute__((always_inline)) { unpack_detail::configured_counters_reset(); });
        }
    }
}

template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void unpack(const Counts& counts, const std::uint32_t in0_byte, const std::uint32_t in1_byte = 0)
{
    if constexpr (runs_on<On>)
    {
        constexpr unpack_params P = unpack_params_from(Pl);
        if constexpr (src_valid_only(P))
        {
            unpack_src_valid_execute(value(counts.rows) * value(counts.cols));
        }
        else
        {
            const std::uint32_t a_byte = in0_on_unpacker_b(Pl) ? in1_byte : in0_byte;
            const std::uint32_t b_byte = in0_on_unpacker_b(Pl) ? in0_byte : in1_byte;
            unpack_prepare<On, Pl, Kept>();
            if constexpr (unpack_detail::held_walk(P))
            {
                static_assert(Pl.walk.tiles_per_run <= unpack_detail::max_streamed_tiles, "unpack: at most 16 streamed tiles per run");
                unpack_walk<P>(
                    a_byte,
                    b_byte,
                    walk_count<Pl.walk.steps_of, Pl.walk.steps>(counts),
                    walk_count<Pl.walk.runs_of, Pl.walk.runs>(counts),
                    walk_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts));
            }
            else
            {
                static_assert(Pl.walk.steps == 1, "unpack: walks of more than one step need a held stream");
                const auto runs  = walk_count<Pl.walk.runs_of, Pl.walk.runs>(counts);
                const auto tiles = walk_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts);
                for (std::uint32_t r = 0; r < value(runs); r++)
                {
                    unpack_execute<P>(a_byte + r * P.a.per_run, P.a.per_tile, b_byte + r * P.b.per_run, P.b.per_tile, tiles);
                }
            }
        }
    }
}

} // namespace llk::llk_lib
