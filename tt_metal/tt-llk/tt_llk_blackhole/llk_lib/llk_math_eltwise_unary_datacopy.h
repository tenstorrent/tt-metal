// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

// local function declarations
inline void eltwise_unary_configure_addrmod(const std::uint32_t dst_format);

// The unpack to dest handshake of the math datacopy, one per kernel: true is the RISC-acknowledged one (this RISC takes its MATH_DONE post back), false
// posts the DEST slot for the unpack thread to take. Every kernel that does 32-bit unpack to dest through _llk_math_eltwise_unary_datacopy_
// specializes it to match its unpack calls: outside the tt-llk test build (ENV_LLK_INFRA) the primary template is left undefined, so a missing
// specialization fails to compile. The tt-llk test build defines the primary as false, the default pair of its unpack calls; a test kernel that
// unpacks with the other handshake specializes it. It is a class template, not a template parameter of _llk_math_eltwise_unary_datacopy_, so the
// function's signature does not depend on it.
template <bool is_fp32_dest_acc_en>
struct u2d_math_risc_ack
#ifdef ENV_LLK_INFRA
{
    static constexpr bool value = false;
}
#endif
;

// The handshake of a datacopy call: only an unpack to dest call has one, so only it needs the specialization.
template <bool unpack_to_dest, bool is_fp32_dest_acc_en>
constexpr bool u2d_math_risc_ack_of()
{
    if constexpr (unpack_to_dest)
    {
        return u2d_math_risc_ack<is_fp32_dest_acc_en>::value;
    }
    else
    {
        return false;
    }
}

// MOVB2D keeps the -0.0 and NaN that ELWADD's 0 + x loses; COL uses it only with exact_col_bcast (4 rows/op vs 8).
// Unlike WH, BH MOVB2D takes SrcA's format from the SrcB bank's implied format, so it needs no SrcA reconfig.
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en, bool acc_to_dest, bool exact_col_bcast>
inline bool eltwise_unary_b2d_uses_movb2d(const std::uint32_t dst_format)
{
    const bool int8 = (dst_format == to_underlying(DataFormat::UInt8)) || (dst_format == to_underlying(DataFormat::Int8));
    return (dst_format == to_underlying(DataFormat::UInt16)) ||
           (!is_fp32_dest_acc_en && !acc_to_dest && !int8 && (bcast_type == BroadcastType::SCALAR || (bcast_type == BroadcastType::COL && exact_col_bcast)));
}

namespace hal_lib
{
namespace datacopy
{
namespace move = hal::move;

// A 32-bit Dest row passes through SrcB as two 16-bit halves: hi16 in SrcB face 1, lo16 in SrcB face 0.
inline constexpr std::uint32_t SRCB_HI16 = move::face(1).row(0);
inline constexpr std::uint32_t SRCB_LO16 = move::face(0).row(0);

// Copy Rows rows of 32-bit Dest, from dest_row, into SrcB as their hi16 and lo16 halves, at row SrcbRow of each half.
template <move::RowCount Rows, std::uint32_t SrcbRow = 0>
inline __attribute__((always_inline)) void split_dest_into_srcb(const std::uint32_t dest_row)
{
    hal::fpu::MatrixUnit.transfer(
        move::Span<move::Dst, move::SrcB> {.from_row = dest_row, .to_row = SRCB_HI16 + SrcbRow, .rows = Rows, .address_modifier = hal::AddressModifier::AddrMod3});
    hal::fpu::MatrixUnit.transfer(move::Span<move::Dst, move::SrcB> {
        .from_row = dest_row, .to_row = SRCB_LO16 + SrcbRow, .rows = Rows, .address_modifier = hal::AddressModifier::AddrMod3, .source_32bit_low = true});
}

// One SrcB half into 32-bit Dest with broadcast B.
template <move::Broadcast B, move::RowCount Rows, bool Lo32, std::uint32_t SrcbRow = 0>
inline __attribute__((always_inline)) void srcb_half_into_dest(const std::uint32_t dest_row)
{
    hal::fpu::MatrixUnit.transfer(move::Span<move::SrcB, move::Dst> {
        .from_row              = (Lo32 ? SRCB_LO16 : SRCB_HI16) + SrcbRow,
        .to_row                = dest_row,
        .rows                  = Rows,
        .broadcast             = B,
        .address_modifier      = hal::AddressModifier::AddrMod3,
        .destination_32bit_low = Lo32});
}

// Write the SrcB halves back into 32-bit Dest with broadcast B, Rows rows at dest_base + each of Offsets: hi16 with
// SrcA=Tf32, then lo16 with SrcA=Float32 and Fp32 dest mode off (BH HW bug: MOVB2D DEST_32B_LOW is ignored while it
// is on), then Fp32 dest mode back on.
template <move::Broadcast B, move::RowCount Rows, std::uint32_t... Offsets>
inline __attribute__((always_inline)) void broadcast_srcb_into_dest(const std::uint32_t dest_base)
{
    set_srca_format<DataFormat::Tf32>();
    (srcb_half_into_dest<B, Rows, false>(dest_base + Offsets), ...);

    set_fp32_enabled<0>();
    set_srca_format<DataFormat::Float32>();
    (srcb_half_into_dest<B, Rows, true>(dest_base + Offsets), ...);

    set_fp32_enabled<1>();
}

// broadcast_srcb_into_dest for two SrcB rows under one set of format switches: SrcB row 0 to dest_base + each of Offsets,
// then SrcB row SecondSrcbRow to dest_base + SecondDestRow + each of Offsets.
template <move::Broadcast B, move::RowCount Rows, std::uint32_t SecondSrcbRow, std::uint32_t SecondDestRow, std::uint32_t... Offsets>
inline __attribute__((always_inline)) void broadcast_two_srcb_rows_into_dest(const std::uint32_t dest_base)
{
    set_srca_format<DataFormat::Tf32>();
    (srcb_half_into_dest<B, Rows, false>(dest_base + Offsets), ...);
    (srcb_half_into_dest<B, Rows, false, SecondSrcbRow>(dest_base + SecondDestRow + Offsets), ...);

    set_fp32_enabled<0>();
    set_srca_format<DataFormat::Float32>();
    (srcb_half_into_dest<B, Rows, true>(dest_base + Offsets), ...);
    (srcb_half_into_dest<B, Rows, true, SecondSrcbRow>(dest_base + SecondDestRow + Offsets), ...);

    set_fp32_enabled<1>();
}

inline constexpr std::uint32_t SETRWC_CLR_AB_SET_AB =
    rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}.operation();
inline constexpr std::uint32_t SETRWC_CLR_AB     = rwc::MathCounter {.flip = rwc::Src::A | rwc::Src::B}.operation();
inline constexpr std::uint32_t SETRWC_CLR_B_CR_B = rwc::MathCounter {.src_b = rwc::AdvanceAndReset(0), .flip = rwc::Src::B}.operation();
inline constexpr std::uint32_t SRCB_CR_RELOAD    = rwc::MathCounter {.src_b = rwc::AdvanceAndReset(0)}.operation();
// With acc_to_dest, also release the zeroed SrcA bank the unpacker publishes per face.
inline constexpr std::uint32_t SRCB_CR_RELOAD_CLR_A = rwc::MathCounter {.src_b = rwc::AdvanceAndReset(0), .flip = rwc::Src::A}.operation();
inline constexpr std::uint32_t SETRWC_CLR_AB_CR_B   = rwc::MathCounter {.src_b = rwc::AdvanceAndReset(0), .flip = rwc::Src::A | rwc::Src::B}.operation();

// Copy through the adder: SrcA + SrcB into Dest, with the other operand zero; Accumulate adds onto Dest instead
// (acc_to_dest, against a zeroed SrcA).
inline std::uint32_t copy_by_add(
    const hal::fpu::SrcBBroadcast broadcast, const hal::AddressModifier addr_mod, const hal::fpu::DestWriteMode dest_write = hal::fpu::DestWriteMode::Overwrite)
{
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = hal::fpu::EltwiseOperation::Add,
        .broadcast        = broadcast,
        .dest_write       = dest_write,
        .address_modifier = addr_mod,
        .dest_row_offset  = 0,
        .release          = hal::fpu::SourceRelease::None});
}

// SrcB rows into Dest, broadcast as given.
inline std::uint32_t srcb_rows_to_dest(const move::RowCount rows, const move::Broadcast broadcast, const hal::AddressModifier addr_mod)
{
    return hal::fpu::MatrixUnit.operation().transfer(
        move::Transfer<move::SrcB, move::Dst> {.from_row = 0, .to_row = 0, .number_of_rows = rows, .broadcast = broadcast, .address_modifier = addr_mod});
}

// Eight SrcA rows into Dest; Lo32 writes the low 16 bits of 32-bit Dest.
template <bool Lo32>
inline constexpr std::uint32_t SRCA_8_ROWS_TO_DEST = hal::fpu::MatrixUnit.operation().transfer(move::Transfer<move::SrcA, move::Dst> {
    .from_row = 0, .to_row = 0, .number_of_rows = move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod2, .destination_32bit_low = Lo32});

} // namespace datacopy
} // namespace hal_lib

/**
 * @brief Copy a tile into the destination register, optionally broadcasting source B.
 *
 * For the unpack-to-dest path with 32-bit data, applies the Blackhole hi16/lo16 broadcast workarounds
 * (Issue #449) and an extra zero-flag clear (budabackend#2730); otherwise runs the preconfigured datacopy MOP.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam unpack_to_dest: Unpack writes directly to dest (vs. via source registers).
 * @tparam acc_to_dest: Accumulate a B2D broadcast into dest instead of overwriting it; must match the init.
 * @param dst_index: Tile index into the destination register.
 * @param src_format: Source data format (DataFormat enum underlying value).
 * @param dst_format: Destination data format (DataFormat enum underlying value).
 * @param tensor_shape: Tile geometry. Only the total face count is used (must be 1, 2, or 4). On 32-bit unpack to dest it
 *        sets how many faces get their Dest zero flags re-cleared (budabackend#2730), so it must cover at least the
 *        faces unpacked to Dest. @ref ckernel::DEFAULT_TENSOR_SHAPE (4 faces) is always valid.
 * @note Call @ref _llk_math_eltwise_unary_datacopy_init_ with matching template args before this
 *       function, and @ref _llk_math_eltwise_unary_datacopy_uninit_ after it to restore modified state.
 * @note On the unpack thread, @ref _llk_unpack_A_ must feed the tile into SrcA/SrcB (or dest for unpack-to-dest),
 *       with the same acc_to_dest.
 */
template <
    DataCopyType type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest            = false,
    bool acc_to_dest               = false>
inline void _llk_math_eltwise_unary_datacopy_(
    const std::uint32_t dst_index,
    const std::uint32_t src_format,
    const std::uint32_t dst_format,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg      = hal::cfg;
    namespace rwc      = hal::counters::rwc;
    namespace datacopy = hal_lib::datacopy;
    namespace tr       = hal::tensix_registers;

    static_assert(!acc_to_dest || (type == DataCopyType::B2D && src_b_bcast_type != BroadcastType::NONE), "acc_to_dest is supported only for B2D broadcasts");
    static_assert(!(acc_to_dest && unpack_to_dest), "acc_to_dest is not supported when unpacking to dest");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    // For 32bit data, each half of DEST can take 16 tiles. Since dest offset is returned as if 16bit data are used, we need to
    // adjust it to offset in faces for 32bit data.
    if (unpack_to_dest && is_32bit_input(src_format, dst_format))
    {
        if constexpr (u2d_math_risc_ack_of<unpack_to_dest, is_fp32_dest_acc_en>())
        {
            hal_lib::math_unpack_to_dest_math_ready_risc_ack();
        }
        else
        {
            hal_lib::math_unpack_to_dest_math_ready();
        }
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        hal_lib::math_unpack_to_dest_tile_ready();

        // The moves take intra-tile rows, so a broadcast points the math dest offset at the tile. A plain copy (NONE) only issues the
        // budabackend#2730 ZEROACC below and, as on Wormhole, does not program the offset: its CLR_16 index is local to a bank (local_tile) and
        // the offset only feeds the bank select, which flips once offset + index reaches 256 for 32-bit data (ZeroScope note, tt-metal#53693).
        // So it clears tile local_tile of the bank the previous op left. Sync half stays below 256 (offset at most base + 192, index <= 15).
        // In sync full a broadcast to DEST tile 4 to 7 leaves an offset of 256 to 448, and every broadcast ends by restoring the bank base
        // (the offset write at the end of the broadcast section), so a plain copy to DEST tile 0 to 3 after it clears its own tile and not the one four above
        // it (test_unpack_a_bcast_restore_lower_copy). A plain copy to DEST tile 4 to 7 under the bank base clears tile - 4, as it does
        // with no broadcast before it; that case is not covered here.
        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        }

        // Due to bug in Blackhole Tensix (more details in budabackend/#2730) when an event with side effect of clearing DEST zero flags
        // (such as Unpack-to-dest or RISC-to-dest) and a ZEROACC instruction from packer occur in the same cycle,
        // zero flags clearing is dropped.
        // To mitigate that, we issue additional zero flag clear instruction immediately after unpack tile to dest is done.
        // RISC-to-dest event is not currently used.

        const std::uint32_t dst_format_masked = masked_data_format(dst_format);
        const int clear_fp32                  = static_cast<int>(
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::Float32) || dst_format_masked == static_cast<std::uint32_t>(DataFormat::Int32) ||
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::UInt32));
        const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
        const std::uint32_t local_tile     = dst_index & (tiles_per_bank - 1);
#pragma GCC unroll 0
        for (std::uint32_t i = 0; i < num_faces; i++)
        {
            // Clears zero flags in DEST for one face
            tr::Dst.mark_valid(
                {.face             = get_dest_index_in_faces(local_tile, i),
                 .width            = clear_fp32 ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16,
                 .address_modifier = hal::AddressModifier::AddrMod3});
        }

        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            // Disable implied SrcA format inference so manual SrcA format switches take effect.
            hal_lib::set_disable_implied_srca_fmt<1>();
            hal_lib::set_srca_format<DataFormat::Float32>();

            // Disable zero flag to prevent mantissa flushing when exponent bits are 0.
            cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Zero_Flag_disabled_src, cfg::Sec::S0, 1>();

            // UNPACK_TO_DEST covers only unpacker 0 and MOVD2B doesn't wait for SrcB valid, so wait for
            // _llk_unpack_A_'s SrcB handoff (unpacker 1) before the broadcasts below write the bank.
            hal_lib::srcb_bank_wait();
        }

        if constexpr (src_b_bcast_type == BroadcastType::ROW)
        {
            // Row broadcast for 32-bit unpack-to-dest: replicate one source row across all 16
            // rows of each face pair. 32-bit dest values are written in two passes (hi16 then lo16)
            // because MOVB2D can only write 16 bits at a time.
            //
            // The sequence, for both source rows at once:
            //   1. MOVD2B(DEST_NORM):    copy hi16 of source row from dest into B register
            //   2. MOVD2B(DEST_32B_LOW): copy lo16 of source row from dest into B register
            //   3. SrcA=Tf32 + MOVB2D(DEST_NORM, MOV_8_ROW_BRCST): broadcast hi16 from B to dest
            //   4. Fp32_enabled=0 (BH HW bug: MOVB2D DEST_32B_LOW ignores writes when Fp32 is on)
            //      SrcA=Float32 + MOVB2D(DEST_32B_LOW, MOV_8_ROW_BRCST): broadcast lo16 from B to dest
            //   5. Fp32_enabled=1: restore FP32 dest mode
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)
            // Both rows go to SrcB first, so each 16-bit half takes one switch set. Source row 0 (DEST row 0, face 0) sits in the first SrcB
            // row of each half, source row 16 (DEST row FACE_R_DIM, face 1) in the row second_row_slot above it.
            constexpr std::uint32_t second_row_slot = 4;
            datacopy::split_dest_into_srcb<hal::move::rows::One>(0);
            datacopy::split_dest_into_srcb<hal::move::rows::One, second_row_slot>(FACE_R_DIM);
            // Row 0 -> faces 0 (rows 0-15) and 2 (rows 32-47), row 16 -> faces 1 (rows 16-31) and 3 (rows 48-63)
            datacopy::broadcast_two_srcb_rows_into_dest<hal::move::Broadcast::Row, hal::move::rows::Eight, second_row_slot, FACE_R_DIM, 0, 8, 32, 40>(0);

            hal::tensix_registers::SrcB.release();
        }
        else if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
        {
            // Scalar broadcast for 32-bit unpack-to-dest: replicate datum[0] of row 0 across
            // every datum in every row of all 4 faces. Same hi16/lo16 split as ROW broadcast,
            // but uses MOV_8_ROW_BRCST_D0_BRCST which broadcasts both across rows AND across
            // all 16 datums within each row.
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)

            // Source scalar is datum 0 of Dest row 0; broadcast over the four faces.
            datacopy::split_dest_into_srcb<hal::move::rows::One>(0);
            datacopy::broadcast_srcb_into_dest<hal::move::Broadcast::Scalar, hal::move::rows::faces(4), 0>(0);

            hal::tensix_registers::SrcB.release();
        }
        else if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // Column broadcast for 32-bit unpack-to-dest: each source row's datum[0] is
            // replicated across all 16 datums of that row, preserving per-row uniqueness.
            // Processes 2 face pairs (row 0: faces 0+1, row 32: faces 2+3). Within
            // each pair, all 16 source rows are extracted in groups of 4, then broadcast
            // via MOV_4_ROWS_D0_BRCST to both the left face (rows 0-15) and the right
            // face (rows 16-31). Same hi16/lo16 split as ROW/SCALAR broadcasts.
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)

#pragma GCC unroll 2
            for (int offset = 0; offset < 2; ++offset)
            {
                // Intra-tile row, a constant once unrolled: the math dest offset points at the tile.
                const std::uint32_t face_base = offset * 2 * FACE_R_DIM;

                // All 16 source rows of the left face, then column 0 broadcast into the left and right faces.
                datacopy::split_dest_into_srcb<hal::move::rows::Face>(face_base);
                datacopy::broadcast_srcb_into_dest<hal::move::Broadcast::Column0, hal::move::rows::Face, 0, 16>(face_base);
            }

            hal::tensix_registers::SrcB.release();
        }

        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            hal_lib::set_disable_implied_srca_fmt<0>();

            // Restore the bank base: a following 32-bit plain copy's ZEROACC runs without programming the offset, and in sync full a
            // broadcast to DEST tile 4 or above leaves an offset of 256 or more, which would aim the clear of a plain copy to a lower tile at the tile
            // four above it. Only sync full needs it (sync half stays below the 256 bound), but it is kept unconditional on purpose: a sync
            // guard here is a branch to keep in step with every op that moves the offset.
            cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(ckernel::get_dest_buffer_base());

            // The 32b path manipulated the flag directly above (tt-llk#449 Fp32_enabled dance); invalidate the
            // tracked state so the next op re-applies the Src zero-substitution flag.
            math::_invalidate_src_zero_flag_state_();
        }
    }
    else
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

        if constexpr (is_fp32_dest_acc_en && src_b_bcast_type != BroadcastType::NONE)
        {
            // UInt16 case needs to use format switching for 32bit dest
            // without the debug bit 11 hack to write into high bits
            // avoiding BroadcastType::NONE mode as that path is used by SFPU
            if (dst_format == to_underlying(DataFormat::UInt16))
            {
                hal_lib::set_disable_implied_srca_fmt<1>();
                cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Zero_Flag_disabled_src, cfg::Sec::S0, 1>();
                hal_lib::set_srca_format<DataFormat::Tf32>();
            }
        }

        if constexpr (type == DataCopyType::A2D)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
        else if constexpr (type == DataCopyType::B2D)
        {
            if constexpr (src_b_bcast_type == BroadcastType::COL)
            {
                // Mop for col broadcast only does 2 outerloops.  Needs to clear B manually and call twice
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                rwc::set<rwc::MathCounter {.flip = rwc::Src::B}>();
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                // With acc_to_dest the MOP already released one zeroed SrcA bank per face.
                rwc::set<rwc::MathCounter {.flip = acc_to_dest ? rwc::Src::B : rwc::Src::A | rwc::Src::B}>();
            }
            else
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
        }

        if constexpr (is_fp32_dest_acc_en && src_b_bcast_type != BroadcastType::NONE)
        {
            // Undo format switching option
            if (dst_format == to_underlying(DataFormat::UInt16))
            {
                hal_lib::set_disable_implied_srca_fmt<0>();
                math::_invalidate_src_zero_flag_state_();
            }
        }

        hal_lib::clear_dst_reg_addr();
    }
}

/**
 * @brief Math side of @ref _llk_unpack_A_block_: copy num_tiles tiles from start_dst_index.
 * @note On unpack to dest, four-face 32-bit tiles at 32-bit DEST take one DEST slot handshake per block; the unpack thread's
 *       @ref _llk_unpack_A_block_ must feed the same block (both threads decide by the same predicate).
 * @tparam type, Dst, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest: As @ref _llk_math_eltwise_unary_datacopy_.
 * @param start_dst_index: First DEST tile of the block.
 * @param num_tiles: Number of tiles of the block.
 * @param src_format: Source data format of the operand in L1.
 * @param dst_format: Destination data format the operand is converted to.
 * @param num_faces: Faces per tile, 1, 2 or 4.
 */
template <DataCopyType type, DstSync Dst, bool is_fp32_dest_acc_en, BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void _llk_math_eltwise_unary_datacopy_block_(
    const std::uint32_t start_dst_index,
    const std::uint32_t num_tiles,
    const std::uint32_t src_format,
    const std::uint32_t dst_format,
    const std::uint32_t num_faces = 4)
{
    static_assert(
        !unpack_to_dest || (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE), "_llk_unpack_A_block_ pairs with the plain A2D copy only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(
        (start_dst_index + num_tiles <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");
    if constexpr (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE && unpack_to_dest && is_fp32_dest_acc_en)
    {
        if (is_32bit_input(src_format, dst_format) && num_faces == 4)
        {
            // One DEST slot post for the block: the unpacker writes the tiles back to back from the first slot's address.
            hal_lib::math_unpack_to_dest_math_ready();
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(start_dst_index);
            hal_lib::math_unpack_to_dest_tile_ready();

            const std::uint32_t dst_format_masked = masked_data_format(dst_format);
            const int clear_fp32                  = static_cast<int>(
                dst_format_masked == (std::uint32_t)DataFormat::Float32 || dst_format_masked == (std::uint32_t)DataFormat::Int32 ||
                dst_format_masked == (std::uint32_t)DataFormat::UInt32);
            const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
            // A block that fills its half takes one clear instead of one per face: the clears sit between the unpack drain and the post
#if !defined(TT_METAL_TTSIM) // one clear (CLR_HALF, zero flags cleared) for the whole half; the per-tile clears below do the rest
            if constexpr (Dst == DstSync::SyncHalf)
            {
                if (num_tiles == tiles_per_bank && (start_dst_index & (tiles_per_bank - 1)) == 0)
                {
                    TT_ZEROACC(p_zeroacc::CLR_HALF, clear_fp32, 1 /*clear zero flags*/, hal::detail::value(hal::AddressModifier::AddrMod3), dest_offset_id % 2);
                    return;
                }
            }
#endif
#pragma GCC unroll 0
            for (std::uint32_t tile = 0; tile < num_tiles; tile++)
            {
                const std::uint32_t local_tile = (start_dst_index + tile) & (tiles_per_bank - 1);
#pragma GCC unroll 0
                for (std::uint32_t i = 0; i < num_faces; i++)
                {
                    hal::tensix_registers::Dst.mark_valid(
                        {.face             = get_dest_index_in_faces(local_tile, i),
                         .width            = clear_fp32 ? hal::tensix_registers::DestWidth::Bits32 : hal::tensix_registers::DestWidth::Bits16,
                         .address_modifier = hal::AddressModifier::AddrMod3});
                }
            }
            return;
        }
    }
    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        _llk_math_eltwise_unary_datacopy_<type, Dst, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest>(
            start_dst_index + tile, src_format, dst_format, ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, num_faces));
    }
}

/**
 * @brief Program the address-mod slots for a datacopy: single-row and 8-row (or 4-row for MOVB2D) dest/source steps.
 *
 * The increment pattern depends on the datacopy direction (A2D walks SrcA, B2D walks SrcB) and broadcast type;
 * B2D uses 4-row steps when it moves with MOVB2D.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam acc_to_dest: B2D broadcast accumulates into dest.
 * @tparam exact_col_bcast: COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest) instead of ELWADD.
 * @param dst_format: Destination data format (DataFormat enum underlying value).
 */
template <DataCopyType type, BroadcastType bcast_type, bool is_fp32_dest_acc_en, bool acc_to_dest, bool exact_col_bcast = false>
inline void eltwise_unary_configure_addrmod(const std::uint32_t dst_format)
{
    namespace addr_mod = hal_lib::addr_mod;

    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod3, hold>();

    // Use srcA for data movement
    if constexpr (type == DataCopyType::A2D) // Overrides BCAST_TYPE when type is A2D
    {
        constexpr addr_mod::Math step_row {.srca = {.incr = 1}, .dest = {.incr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod0, step_row>();

        // Just unpack into A and move to Dest
        constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
        addr_mod::set<hal::AddressModifier::AddrMod2, step_rows>();
    }
    else
    {
        if constexpr (bcast_type == BroadcastType::ROW || bcast_type == BroadcastType::SCALAR)
        {
            // SrcB holds the broadcast row, so only Dest steps.
            constexpr addr_mod::Math step_row {.dest = {.incr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod0, step_row>();

            // Just unpack into B and move to Dest
            constexpr addr_mod::Math step_rows {.dest = {.incr = 8}};
            addr_mod::set<hal::AddressModifier::AddrMod2, step_rows>();
        }
        else
        {
            constexpr addr_mod::Math step_row {.srcb = {.incr = 1}, .dest = {.incr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod0, step_row>();

            // Just unpack into B and move to Dest
            if (eltwise_unary_b2d_uses_movb2d<bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format)) // MOVB2D moves 4 rows per op
            {
                constexpr addr_mod::Math step_four_rows {.srcb = {.incr = 4}, .dest = {.incr = 4}};
                addr_mod::set<hal::AddressModifier::AddrMod2, step_four_rows>();
            }
            else
            {
                constexpr addr_mod::Math step_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
                addr_mod::set<hal::AddressModifier::AddrMod2, step_rows>();
            }
        }
    }
}

/**
 * @brief Program the datacopy MOP, selecting the move instruction (MOVA2D/MOVB2D/ELWADD) per direction, format, and broadcast.
 *
 * A2D normally uses MOVA2D but falls back to ELWADD when dest is FP32/INT (except UInt16, which stays on MOVA2D) or the datum is UInt8; B2D uses
 * MOVB2D (or ELWADD for column broadcast without exact_col_bcast, column/scalar broadcast into an FP32 dest, and every broadcast with
 * acc_to_dest) with loop counts derived from the broadcast type.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam tilize: Pack in tilize layout (A2D only); collapses the outer loop to a single iteration.
 * @tparam is_int_fpu_en: Enable integer FPU datapath (forces the ELWADD move path like FP32 dest).
 * @tparam acc_to_dest: B2D broadcast accumulates into dest (ELWADD with dest accumulate against a zeroed SrcA).
 * @tparam exact_col_bcast: COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest) instead of ELWADD.
 * @param rows_per_inst: Rows moved per instruction (selects single-row vs. multi-row addr mode and loop count).
 * @param total_rows: Total rows to move across the inner loop.
 * @param tensor_shape: Tile geometry; only the total face count is used today.
 * @param dst_format: Destination data format (DataFormat enum underlying value); selects UInt16 special-casing.
 */
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType bcast_type = BroadcastType::NONE,
    bool tilize              = false,
    bool is_int_fpu_en       = false,
    bool acc_to_dest         = false,
    bool exact_col_bcast     = false>
inline void eltwise_unary_configure_mop(
    std::uint32_t rows_per_inst, std::uint32_t total_rows, const ckernel::TensorShape tensor_shape, const std::uint32_t dst_format)
{
    namespace mop      = hal::mop;
    namespace move     = hal::move;
    namespace datacopy = hal_lib::datacopy;

    LLK_VALIDATE_TENSOR_SHAPE_MATH("eltwise_unary_configure_mop", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();

    if constexpr (type == DataCopyType::A2D)
    {
        std::uint32_t innerloop = (rows_per_inst == p_mova2d::MOV_1_ROW) ? total_rows : (total_rows >> 3);
        std::uint32_t outerloop = tilize ? 1 : num_faces;

        if (((is_fp32_dest_acc_en || is_int_fpu_en) && !(dst_format == to_underlying(DataFormat::UInt16))) || (dst_format == to_underlying(DataFormat::UInt8)))
        {
            // use elwadd to handle unpacking data into src A as fp16, but dest is in fp32 mode OR to handle uint8 datums
            mop::program(mop::loop(
                outerloop,
                mop::loop(innerloop, datacopy::copy_by_add(hal::fpu::SrcBBroadcast::None, hal::AddressModifier::AddrMod2)),
                datacopy::SETRWC_CLR_AB_SET_AB));
        }
        else if (is_fp32_dest_acc_en && (dst_format == to_underlying(DataFormat::UInt16)))
        {
            // Typecasting uint16 to 32bit data, need data to be written to lower 16 bits without modification
            // to be consumed by SFPU easily.
            mop::program(mop::loop(outerloop, mop::loop(innerloop, datacopy::SRCA_8_ROWS_TO_DEST<true>), datacopy::SETRWC_CLR_AB_SET_AB));
        }
        else
        {
            mop::program(mop::loop(outerloop, mop::loop(innerloop, datacopy::SRCA_8_ROWS_TO_DEST<false>), datacopy::SETRWC_CLR_AB_SET_AB));
        }
    }
    else if constexpr (type == DataCopyType::B2D)
    {
        const hal::AddressModifier addr_mod = (rows_per_inst == p_movb2d::MOV_1_ROW) ? hal::AddressModifier::AddrMod0 : hal::AddressModifier::AddrMod2;
        std::uint32_t innerloop             = (rows_per_inst == p_movb2d::MOV_1_ROW) ? total_rows : (total_rows >> 2);
        // One outer iteration per face: end_op clears a SrcB DVALID each iteration.
        std::uint32_t outerloop = num_faces;
        const bool use_movb2d   = eltwise_unary_b2d_uses_movb2d<bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format);

        if constexpr (bcast_type == BroadcastType::COL)
        {
            innerloop = 16 >> 3; // elwadd produces 8 rows per op
            // The mop only runs for 2 outer loops and mop is called twice for col broadcast
            outerloop = 2;
            if (use_movb2d)
            {
                innerloop = 16 >> 2; // each op moves 4 rows
            }
        }
        else if constexpr (bcast_type == BroadcastType::ROW)
        {
            innerloop = (total_rows >> 3);
        }
        else if constexpr (bcast_type == BroadcastType::SCALAR)
        {
            outerloop = 1;
            innerloop = num_faces * (total_rows >> 3);
        }

        // MOVB2D cannot accumulate, so acc_to_dest always takes ELWADD; the init rejects UInt16.
        constexpr hal::fpu::DestWriteMode dest_write = acc_to_dest ? hal::fpu::DestWriteMode::Accumulate : hal::fpu::DestWriteMode::Overwrite;

        if constexpr (bcast_type == BroadcastType::SCALAR)
        {
            // MOVB2D(MOV_8_ROW_BRCST_D0_BRCST) or ELWADD(SRCB_BCAST_ALL)
            const std::uint32_t copy_op = use_movb2d ? datacopy::srcb_rows_to_dest(move::rows::Eight, move::Broadcast::Scalar, addr_mod)
                                                     : datacopy::copy_by_add(hal::fpu::SrcBBroadcast::Scalar, addr_mod, dest_write);
            mop::program(mop::loop(outerloop, mop::loop(innerloop, copy_op), datacopy::SETRWC_CLR_AB));
        }
        else if constexpr (bcast_type == BroadcastType::COL)
        {
            // MOVB2D(MOV_4_ROWS_D0_BRCST) or ELWADD(SRCB_BCAST_COL)
            const std::uint32_t copy_op = use_movb2d ? datacopy::srcb_rows_to_dest(move::rows::Four, move::Broadcast::Column0, addr_mod)
                                                     : datacopy::copy_by_add(hal::fpu::SrcBBroadcast::Column, addr_mod, dest_write);
            // With acc_to_dest, _llk_unpack_A_ publishes one zeroed SrcA bank per face.
            constexpr std::uint32_t end_op = acc_to_dest ? datacopy::SRCB_CR_RELOAD_CLR_A : datacopy::SRCB_CR_RELOAD;
            mop::program(mop::loop(outerloop, mop::loop(innerloop, copy_op), end_op));
        }
        else if constexpr (bcast_type == BroadcastType::ROW && acc_to_dest)
        {
            // _llk_unpack_A_ publishes one SrcB face and one zeroed SrcA bank per face.
            mop::program(mop::loop(
                outerloop, mop::loop(innerloop, datacopy::copy_by_add(hal::fpu::SrcBBroadcast::Row, addr_mod, dest_write)), datacopy::SETRWC_CLR_AB_CR_B));
        }
        else if constexpr (bcast_type == BroadcastType::ROW)
        {
            mop::program(mop::loop(
                outerloop, mop::loop(innerloop, datacopy::srcb_rows_to_dest(move::rows::Eight, move::Broadcast::Row, addr_mod)), datacopy::SETRWC_CLR_B_CR_B));
        }
        else
        {
            // MOV_1_ROW or MOV_4_ROWS
            LLK_ASSERT(rows_per_inst == p_movb2d::MOV_1_ROW || rows_per_inst == p_movb2d::MOV_4_ROWS, "B2D datacopy moves 1 or 4 rows per instruction");
            const move::RowCount rows = (rows_per_inst == p_movb2d::MOV_4_ROWS) ? move::rows::Four : move::rows::One;
            mop::program(
                mop::loop(outerloop, mop::loop(innerloop, datacopy::srcb_rows_to_dest(rows, move::Broadcast::None, addr_mod)), datacopy::SETRWC_CLR_B_CR_B));
        }
    }
}

/**
 * @brief Initialize the math thread (address mods and MOP) for an elementwise unary datacopy.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam is_int_fpu_en: Enable integer FPU datapath.
 * @tparam pack_mode: Packing layout, values = <Default/Tilize>
 * @tparam acc_to_dest: Accumulate a B2D broadcast into dest instead of overwriting it; must match @ref _llk_unpack_A_init_ and
 *         @ref _llk_unpack_A_ (a mismatch drops the accumulation or hangs on SrcA). Needs a set dst_format that is not UInt16,
 *         and FP32 dest for Int8/UInt8/Int32; not supported with unpack-to-dest.
 * @tparam exact_col_bcast: B2D COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest, slower) instead of ELWADD.
 * @param tensor_shape: Tile geometry (face_r_dim, face grid). Total face count must be 1, 2, or 4.
 * @param dst_format: Destination data format (DataFormat enum underlying value); 255 means unset.
 * @note COL broadcast supports only a full 32x32 tile (16-row faces, 2x2 face grid).
 * @note On the unpack thread, pair with @ref _llk_unpack_A_init_ (copy/transpose) or @ref _llk_unpack_tilize_init_ (tilize),
 * which feed the tile.
 * @note @ref _llk_math_eltwise_unary_datacopy_ runs the configured op with matching template args.
 */
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en             = false,
    PackMode pack_mode             = PackMode::Default,
    bool acc_to_dest               = false,
    bool exact_col_bcast           = false>
inline void _llk_math_eltwise_unary_datacopy_init_(
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t dst_format = 255)
{
    static_assert(!acc_to_dest || (type == DataCopyType::B2D && src_b_bcast_type != BroadcastType::NONE), "acc_to_dest is supported only for B2D broadcasts");
    static_assert(
        !exact_col_bcast || (type == DataCopyType::B2D && src_b_bcast_type == BroadcastType::COL), "exact_col_bcast applies only to B2D COL broadcast");
    if constexpr (acc_to_dest)
    {
        // ELWADD accumulates, so UInt16 (MOVB2D only) and an unset format are rejected; INT8 math needs FP32 dest.
        LLK_ASSERT(dst_format != 255 && dst_format != to_underlying(DataFormat::UInt16), "acc_to_dest broadcast needs a set dst_format other than UInt16");
        LLK_ASSERT(is_fp32_dest_acc_en || !is_int8_or_int32_format(dst_format), "acc_to_dest broadcast of Int8/UInt8/Int32 requires FP32 Dest mode");
    }
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Tilize,
        "Blackhole _llk_math_eltwise_unary_datacopy_init_ supports only PackMode::Default and PackMode::Tilize");
    constexpr bool tilize = (pack_mode == PackMode::Tilize);
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_init_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    if constexpr (src_b_bcast_type == BroadcastType::COL)
    {
        // The COL MOP covers two faces and the execute runs it twice, so it needs a full 32x32 tile
        // (4 faces of 16 rows). A 1x32 tile was seen to hang on Wormhole.
        LLK_ASSERT(
            tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM &&
                tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM,
            "Column broadcast datacopy supports only 32x32 tiles");
    }
    eltwise_unary_configure_addrmod<type, src_b_bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format);

    if constexpr (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE)
    {
        // Tilize: math MOP iterates over all faces of the tile (num_faces * 16 rows).
        // Non-tilize: single 16-row face pair (MOV_8_ROWS runs twice under the hood).
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, tilize, is_int_fpu_en>(
            p_mova2d::MOV_8_ROWS, tilize ? (num_faces * 16) : 16, tensor_shape, dst_format);
    }
    else if constexpr (type == DataCopyType::B2D)
    {
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, false /*tilize*/, false /*is_int_fpu_en*/, acc_to_dest, exact_col_bcast>(
            p_movb2d::MOV_4_ROWS, 16, tensor_shape, dst_format);
    }

    hal_lib::enable_src_dvalid_clear();

    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Uninitialize after an elementwise unary datacopy, undoing init-time workarounds.
 *
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam unpack_to_dest: Whether unpack wrote directly to dest.
 * unpack-to-dest.
 */
template <BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void _llk_math_eltwise_unary_datacopy_uninit_()
{
}
