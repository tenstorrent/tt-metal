// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "tensor_shape.h"

using namespace ckernel;

namespace hal_lib
{
namespace mul_reduce_scalar
{
namespace move = hal::move;

template <typename = void>
inline void srca_bank_wait()
{
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SrcAValid>();
}

template <typename = void>
inline void wait_sfpu()
{
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle>();
}

// Dest tile Tile (rows Tile * 64 .. + 63) into SrcA faces 0..3.
template <std::uint32_t Tile>
inline constexpr move::Span<move::Dst, move::SrcA> dest_tile_to_srca {
    .from_row = Tile * 64, .to_row = move::face(0).row(0), .rows = move::rows::faces(4), .address_modifier = hal::AddressModifier::AddrMod0};

// Dest rows 0..63 into SrcB faces 0..3.
inline constexpr move::Span<move::Dst, move::SrcB> dest_tile_to_srcb {
    .from_row = move::face(0).row(0), .to_row = move::face(0).row(0), .rows = move::rows::faces(4), .address_modifier = hal::AddressModifier::AddrMod1};

template <typename = void>
inline __attribute__((always_inline)) void srca_cr_plus_8()
{
    hal::counters::rwc::set<hal::counters::rwc::MathCounter {.src_a = hal::counters::rwc::AdvanceAndReset(8)}>();
}

} // namespace mul_reduce_scalar
} // namespace hal_lib

/*************************************************************************
 * LLK MUL REDUCE SCALAR - Low-level reduce operations for fused mul+reduce
 *************************************************************************/

/**
 * @brief Execute GAPOOL operations with optional high fidelity phases
 *
 * Executes the appropriate number of GAPOOL instructions based on fidelity level.
 * For high fidelity (math_fidelity > LoFi), executes Number of Fidelity Phases - 1
 * iterations with hal::AddressModifier::AddrMod2, followed by one final GAPOOL with hal::AddressModifier::AddrMod0.
 *
 * @tparam math_fidelity: MathFidelity value LoFi, HiFi2, HiFi3, HiFi4
 */
template <MathFidelity math_fidelity>
inline void execute_high_fidelity_gapool()
{
    constexpr hal::Operation gapool_phase = hal_lib::reduce_pool(PoolType::SUM, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 0);
    constexpr hal::Operation gapool_last  = hal_lib::reduce_pool(PoolType::SUM, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0);
    if constexpr (math_fidelity >= MathFidelity::HiFi2)
    {
        hal::run(gapool_phase);
    }
    if constexpr (math_fidelity >= MathFidelity::HiFi3)
    {
        hal::run(gapool_phase);
    }
    if constexpr (math_fidelity >= MathFidelity::HiFi4)
    {
        hal::run(gapool_phase);
    }

    hal::run(gapool_last);
}

/**
 * @brief Move destination tile to source registers for mul_reduce_scalar
 *
 * Moves data from destination registers to source A or B registers.
 *
 * @tparam binary_reuse_dest Direction: DEST_TO_SRCA or DEST_TO_SRCB
 * @param idst Destination tile index (0-7)
 */
template <EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void _llk_math_mul_reduce_scalar_move_dest_to_src_([[maybe_unused]] std::uint32_t idst = 0)
{
    namespace mul_reduce_scalar = hal_lib::mul_reduce_scalar;
    namespace cfg               = hal::cfg;
    namespace rwc               = hal::counters::rwc;

    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA)
    {
        if (idst == 0)
        {
            cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(get_dest_buffer_base());
            hal_lib::clear_dst_reg_addr();
        }

        mul_reduce_scalar::srca_bank_wait();

        // The switch below only encodes tiles 0..7; any higher idst would silently reuse stale SrcA.
        LLK_ASSERT(idst < 8, "mul_reduce_scalar move_dest_to_src: idst must be 0..7");
        switch (idst)
        {
            case 0:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<0>>();
                break;
            case 1:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<1>>();
                break;
            case 2:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<2>>();
                break;
            case 3:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<3>>();
                break;
            case 4:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<4>>();
                break;
            case 5:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<5>>();
                break;
            case 6:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<6>>();
                break;
            case 7:
                hal_lib::move<mul_reduce_scalar::dest_tile_to_srca<7>>();
                break;
            default:
                break;
        }
    }
    else if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        hal_lib::srcb_bank_wait();
        // dst may have been written by the SFPU just before this move (e.g. a fill). The MATH bit in the
        // bank wait only tracks FPU writes, so also drain the SFPU before the FPU copies dst into SrcB.
        mul_reduce_scalar::wait_sfpu();

        rwc::set<rwc::MathCounter {.src_b = rwc::Set(0), .dest = rwc::Set(0)}>();

        hal_lib::move<mul_reduce_scalar::dest_tile_to_srcb>();
    }
}

/**
 * @brief Configure address modifiers for mul_reduce_scalar operations
 *
 * Sets up address modifiers for source A, source B, destination, and fidelity
 * registers based on the specified math fidelity level.
 *
 * @tparam MathFidelity math_fidelity -> MathFidelity value LoFi, HiFi2, HiFi3, HiFi4
 */
template <MathFidelity math_fidelity>
inline void mul_reduce_scalar_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    constexpr std::uint32_t FIDELITY_INCREMENT = 1;
    constexpr bool HIGH_FIDELITY               = is_high_fidelity(math_fidelity);

    constexpr addr_mod::Math reset_fidelity {.fidelity = {.clr = 1}};
    constexpr addr_mod::Math next_srca_face_reset_fidelity {.srca = {.incr = 16}, .fidelity = {.clr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod0, reset_fidelity>();
    addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_reset_fidelity>();

    if constexpr (HIGH_FIDELITY)
    {
        constexpr addr_mod::Math next_fidelity_phase {.fidelity = {.incr = FIDELITY_INCREMENT}};
        addr_mod::set<hal::AddressModifier::AddrMod2, next_fidelity_phase>();
    }
}

/**
 * @brief Initialize reduce for mul_reduce_scalar operation
 *
 * Configures address modifiers and resets counters for the fused
 * multiply-reduce-scalar operation.
 *
 * @tparam is_fp32_dest_acc_en If true, enables FP32 destination accumulation
 * @tparam MATH_FIDELITY_DESC Math fidelity descriptor (0 = default, higher = more precision)
 * @tparam enforce_fp32_accumulation If true, enforces FP32 accumulation (requires is_fp32_dest_acc_en)
 */
template <bool is_fp32_dest_acc_en, MathFidelity math_fidelity, bool enforce_fp32_accumulation = false>
inline void _llk_math_mul_reduce_scalar_init_()
{
    namespace cfg = hal::cfg;

    mul_reduce_scalar_configure_addrmod<math_fidelity>();

    if constexpr (enforce_fp32_accumulation)
    {
        static_assert(is_fp32_dest_acc_en, "FP32 Dest must be enabled for FP32 accumulation");
    }
    hal_lib::enable_src_dvalid_clear();
    hal_lib::reset_counters_abd_f();
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Perform column reduction for mul_reduce_scalar (accumulates across tiles)
 *
 * Performs column-wise reduction that accumulates results into the specified
 * destination tile. Used in a loop to accumulate multiple input tiles.
 *
 * @tparam MATH_FIDELITY_DESC Math fidelity descriptor (0 = default, higher = more precision)
 * @param dst_index Destination tile index to accumulate into (0-7)
 * @param tensor_shape Shape of the operand tile (4 faces for 32x32, 2 faces for a 16x32 tiny tile)
 */
template <MathFidelity math_fidelity>
inline void _llk_math_mul_reduce_column_(const std::uint32_t dst_index, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace mul_reduce_scalar = hal_lib::mul_reduce_scalar;
    namespace rwc               = hal::counters::rwc;

    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");

    // A 32x16 narrow tile has fewer face-columns than face-rows; mirror generic llk_math_reduce.h.
    const bool is_narrow_tile         = tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim;
    const std::uint32_t num_row_tiles = tensor_shape.num_faces_r_dim;

    // dst[dst_index] may have just been zeroed through the SFPU; GAPOOL accumulates into it, so drain first.
    mul_reduce_scalar::wait_sfpu();
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    hal_lib::clear_dst_reg_addr();

    for (std::uint32_t row_tile = 0; row_tile < num_row_tiles; row_tile++)
    {
        execute_high_fidelity_gapool<math_fidelity>();

        if ((!is_narrow_tile) && (tensor_shape.total_num_faces() > 1))
        {
            mul_reduce_scalar::srca_cr_plus_8();
            mul_reduce_scalar::srca_cr_plus_8();

            execute_high_fidelity_gapool<math_fidelity>();
        }

        if (row_tile == 0)
        {
            mul_reduce_scalar::srca_cr_plus_8();
            mul_reduce_scalar::srca_cr_plus_8();
            hal_lib::clear_dst_reg_addr();
        }
        else
        {
            rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .dest = rwc::Set(0)}>();
        }
    }
}

/**
 * @brief Perform final scalar reduction for mul_reduce_scalar
 *
 * Collapses a column-reduced tile into a single scalar value stored in the
 * first element of the output tile.
 *
 * @tparam MATH_FIDELITY_DESC Math fidelity descriptor (0 = default, higher = more precision)
 */
template <MathFidelity math_fidelity>
inline void _llk_math_mul_reduce_scalar_()
{
    namespace move = hal::move;

    hal_lib::srcb_bank_wait();

    // Copy row 0 from dest to srcB (rows 16-31 as scratch) and transpose
    hal::fpu::MatrixUnit.transfer<move::Transfer<move::Dst, move::SrcB> {
        .from_row         = move::face(0).row(0),
        .to_row           = move::face(1).row(0),
        .number_of_rows   = move::rows::One,
        .address_modifier = hal::AddressModifier::AddrMod0}>();
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();
    hal::tensix_registers::SrcB.transpose();
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();

    // Copy all 16 rows from srcB to srcA
    // SrcB face 1 -> SrcA face 0: four MOVB2A
    hal_lib::move<move::Span<move::SrcB, move::SrcA> {
        .from_row = move::face(1).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = hal::AddressModifier::AddrMod0}>();
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();

    hal::tensix_registers::Dst.mark_invalid<hal::tensix_registers::DstMarkInvalid {
        .scope            = hal::tensix_registers::ZeroScope::SingleRow,
        .index            = 0,
        .width            = hal::tensix_registers::DestWidth::Bits16,
        .address_modifier = hal::AddressModifier::AddrMod0}>();

    execute_high_fidelity_gapool<math_fidelity>();
}

/**
 * @brief Clear data valid flags after mul_reduce_scalar operation
 *
 * Clears DVALID flags and resets all counters. Should be called after
 * mul_reduce_scalar operations are complete.
 */
template <typename = void>
inline void _llk_math_mul_reduce_scalar_clear_dvalid_()
{
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).release();
    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Clear one reused product slot without touching the cross-chunk accumulator.
 *
 * `mul_reduce_scalar_init` must have configured the non-incrementing `ADDR_MOD_1`.
 *
 * @tparam dst_capacity Logical DEST tile capacity (2..8); the final slot `dst_capacity - 1` is reserved.
 * @tparam is_fp32_dest_acc_en Whether FP32 DEST accumulation is enabled.
 * @param dst_index Product tile slot to clear (`< dst_capacity - 1`).
 */
template <std::uint32_t dst_capacity, bool is_fp32_dest_acc_en>
inline void _llk_math_mul_reduce_scalar_clear_product_tile_(const std::uint32_t dst_index)
{
    static_assert(dst_capacity >= 2 && dst_capacity <= 8);
    LLK_ASSERT(dst_index < dst_capacity - 1, "product clear must preserve the accumulator");

    // Finish the preceding chunk's SFPU read before clearing its product slots.
    namespace sync = hal::sync;
    namespace tr   = hal::tensix_registers;
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle>();
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    constexpr std::uint32_t tiles_per_bank = is_fp32_dest_acc_en ? 4 : 8;
    const std::uint32_t local_tile         = dst_index & (tiles_per_bank - 1);
    // ZEROACC selects the bank from the destination offset. Face indices must
    // stay bank-relative, including slots 4..6 with FP32/full-dest sync.
    // Keep the offset at the tile start: advancing it face-by-face can trigger
    // Blackhole's CLR_16 bank-selection issue (tt-metal#53693).
#pragma GCC unroll 4
    for (std::uint32_t face = 0; face < 4; ++face)
    {
        tr::Dst.mark_invalid(tr::DstMarkInvalid {
            .scope            = tr::ZeroScope::Face,
            .index            = get_dest_index_in_faces(local_tile, face),
            .width            = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16,
            .address_modifier = hal::AddressModifier::AddrMod1});
    }
}
