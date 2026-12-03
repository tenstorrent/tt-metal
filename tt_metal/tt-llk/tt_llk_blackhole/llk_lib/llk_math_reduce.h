// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

namespace hal_lib
{

// p_setrwc::CLR_NONE / CLR_AB as an FPU source release.
constexpr hal::fpu::SourceRelease reduce_release(const std::uint32_t clear_mode)
{
    return clear_mode == p_setrwc::CLR_AB ? hal::fpu::SourceRelease::Both : hal::fpu::SourceRelease::None;
}

constexpr hal::Operation reduce_mvmul(const std::uint32_t clear_mode, const hal::AddressModifier addr_mod, const std::uint16_t dst)
{
    return hal::fpu::MatrixUnit.operation().matmul(
        hal::fpu::Matmul {.address_modifier = addr_mod, .dest_row_offset = dst, .release = reduce_release(clear_mode)});
}

constexpr hal::Operation reduce_pool(const PoolType type, const std::uint32_t clear_mode, const hal::AddressModifier addr_mod, const std::uint16_t dst)
{
    return hal::fpu::MatrixUnit.operation().pool(hal::fpu::Pool {
        .function         = type == PoolType::MAX ? hal::fpu::PoolFunction::Maximum : hal::fpu::PoolFunction::Sum,
        .address_modifier = addr_mod,
        .dest_row_offset  = dst,
        .release          = reduce_release(clear_mode)});
}

inline constexpr std::uint32_t setrwc_clr_ab_abd_f =
    rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B, .clear_fidelity = true}.operation();
inline constexpr std::uint32_t setrwc_clr_ab_b = rwc::MathCounter {.src_b = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}.operation();

} // namespace hal_lib

// local function declarations
template <PoolType type, ReduceDim dim, MathFidelity math_fidelity>
inline void reduce_configure_addrmod(const ckernel::TensorShape& tensor_shape);

template <PoolType type, ReduceDim dim, MathFidelity math_fidelity>
inline void reduce_configure_mop(const ckernel::TensorShape& tensor_shape);

/**
 * @brief Transpose the pooled row result through SrcB so a row reduction lands as a column in the destination register.
 *
 * Only used for MAX pool (GMPOOL does column wise max of SrcA only).
 *
 * @tparam is_int_fpu_en: Cast int32 dest datums to int8 (via SFPU) before moving to SrcB.
 */
template <bool is_int_fpu_en>
inline void reduce_row_perform_transpose()
{
    // The MOVD2B/ELWADD below read the Src zero substitution flag (FlushDenormals = !flag).
    // A datum whose low byte is zero (e.g. bf16 0x4400 = 768.0) would be flushed to 0 mid-reduction,
    // corrupting the sum. Disable the flag (via the math state tracker) around the transpose+add, then
    // return it to the operand driven baseline. WH does the same in its fp32 transpose.
    namespace cfg  = hal::cfg;
    namespace move = hal::move;
    namespace rwc  = hal::counters::rwc;
    namespace sync = hal::sync;

    ckernel::math::_configure_preserve_zero_flag_state_();

    if constexpr (is_int_fpu_en)
    {
        sync::wait::stall<sync::StallTarget::Sfpu, sync::StallCondition::MathIdle>();
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT8, ADDR_MOD_0, 0);
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 2);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT8, ADDR_MOD_0, 2);
        sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Fp16aForce::Enable, cfg::Sec::S0, 1>();
    }

    // Move pooled result to SrcB rows 16–31 and transpose
    // The CR_D bit has no effect without SET_D, so the HAL leaves it out.
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0)}>();
    constexpr move::Transfer<move::Dst, move::SrcB> dest_row0_to_srcb_row16 {
        .from_row         = move::face(0).row(0),
        .to_row           = move::face(1).row(0),
        .number_of_rows   = move::rows::One,
        .address_modifier = hal::AddressModifier::AddrMod0};
    hal::fpu::MatrixUnit.transfer<dest_row0_to_srcb_row16>();
    hal::tensix_registers::SrcB.transpose();
    hal::fpu::MatrixUnit.transfer<dest_row0_to_srcb_row16>();

    if constexpr (is_int_fpu_en)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Fp16aForce::Enable, cfg::Sec::S0, 0>();
    }

    // Add transposed SrcB into Dest through a zeroed SrcA
    rwc::set<rwc::MathCounter {.src_b = rwc::AdvanceAndReset(8)}>();
    rwc::set<rwc::MathCounter {.src_b = rwc::AdvanceAndReset(8)}>();
    // Zero the math thread's current SrcA bank
    hal::tensix_registers::SrcA.zero_out();
    constexpr hal::fpu::Eltwise add_srcb {
        .operation        = hal::fpu::EltwiseOperation::Add,
        .broadcast        = hal::fpu::SrcBBroadcast::None,
        .dest_write       = hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = hal::AddressModifier::AddrMod1,
        .dest_row_offset  = 0,
        .release          = hal::fpu::SourceRelease::None};
    hal::fpu::MatrixUnit.eltwise<add_srcb>();
    hal::fpu::MatrixUnit.eltwise<add_srcb>();

    // Restore the operand-driven baseline for the currently configured formats.
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Pool one face into the destination register, dispatching to the right pool instruction for the op type.
 *
 * MAX uses GMPOOL; SUM/AVG use GAPOOL directly (LoFi) or the preconfigured MOP followed by a DVALID clear (high fidelity).
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam high_fidelity: Run the multi-phase fidelity MOP instead of a single GAPOOL.
 * @tparam clear_mode: Source-clear mode applied after pooling (p_setrwc::CLR_* value).
 * @tparam index: Destination-register offset (the GMPOOL/GAPOOL dst field) the pooled result is written to.
 */
template <PoolType type, bool high_fidelity, std::uint32_t clear_mode, std::uint32_t index = 0>
inline void reduce_pool_op()
{
    static_assert(clear_mode == p_setrwc::CLR_NONE || clear_mode == p_setrwc::CLR_AB, "reduce pools release no source or both");
    if constexpr (type == PoolType::MAX)
    {
        constexpr hal::Operation gmpool = hal_lib::reduce_pool(PoolType::MAX, clear_mode, hal::AddressModifier::AddrMod0, index);
        hal::run(gmpool);
    }
    else if constexpr (high_fidelity)
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        if constexpr (clear_mode != p_setrwc::CLR_NONE)
        {
            (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).release();
        }
    }
    else
    {
        constexpr hal::Operation gapool = hal_lib::reduce_pool(type, clear_mode, hal::AddressModifier::AddrMod0, index);
        hal::run(gapool);
    }
}

/**
 * @brief Pool one row of faces, clearing SrcA/B between faces and keeping the final result.
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam high_fidelity: Run the multi-phase fidelity MOP instead of a single GAPOOL.
 * @param num_faces_c_dim: Number of column faces in the row.
 */
template <PoolType type, bool high_fidelity>
inline void reduce_row_pool_all_faces(const std::uint32_t num_faces_c_dim)
{
    for (std::uint32_t col_num = 0; col_num < num_faces_c_dim - 1; col_num++)
    {
        reduce_pool_op<type, high_fidelity, p_setrwc::CLR_AB, 0>();
    }
    reduce_pool_op<type, high_fidelity, p_setrwc::CLR_NONE, 0>();
}

/**
 * @brief Advance the dest counter past the current face row so the next row writes to the correct offset.
 *
 * @param is_narrow_tile: True when tile width < tile height (num_faces_c < num_faces_r), halving the stride.
 */
inline void reduce_row_advance_dest(const bool is_narrow_tile)
{
    namespace rwc = hal::counters::rwc;

    // Three times for a full tile, once for a narrow one
    constexpr rwc::MathCounter dest_cr_plus_8 {.dest = rwc::AdvanceAndReset(8)};
    if (!is_narrow_tile)
    {
        rwc::set<dest_cr_plus_8>();
        rwc::set<dest_cr_plus_8>();
    }
    rwc::set<dest_cr_plus_8>();
    rwc::set<rwc::MathCounter {.src_b = rwc::Set(0), .dest = rwc::AdvanceAndReset(8), .flip = rwc::Src::A | rwc::Src::B}>();
}

/**
 * @brief Configure the reduce MOP for all paths: REDUCE_ROW SUM/AVG records a dual replay-buffer
 *        MOP, high-fidelity COL/SCALAR programs a multi-phase GAPOOL loop, all other paths need no MOP.
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam dim: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param tensor_shape: Tile shape determining face count and dest stride.
 */
template <PoolType type, ReduceDim dim, MathFidelity math_fidelity>
inline void reduce_configure_mop(const ckernel::TensorShape& tensor_shape)
{
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    if constexpr (dim == ReduceDim::REDUCE_ROW && type != PoolType::MAX)
    {
        if (tensor_shape.total_num_faces() == 4)
        {
            constexpr std::uint32_t last_clr    = high_fidelity ? p_setrwc::CLR_NONE : p_setrwc::CLR_AB;
            constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
            constexpr hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset /*start*/, 8 /*count*/};

            hal::replay::record<replay_range>(
                []
                {
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0));
                    hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0));
                    hal::run(hal_lib::reduce_mvmul(last_clr, hal::AddressModifier::AddrMod3, 0));
                });

            constexpr std::uint32_t replay_op = hal::replay::get_operation<replay_range>();
            if constexpr (high_fidelity)
            {
                hal::mop::program(hal::mop::loop(1, hal::mop::loop(inner_loops, replay_op), hal_lib::setrwc_clr_ab_abd_f));
            }
            else
            {
                hal::mop::program(hal::mop::loop(1, hal::mop::loop(inner_loops, replay_op)));
            }
        }
        else
        {
            constexpr std::uint32_t fid_count = (math_fidelity == MathFidelity::LoFi) ? 1 : to_underlying(math_fidelity);
            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset /*start*/, tensor_shape.num_faces_c_dim * 2 * fid_count};

            hal::replay::record(
                replay_range,
                [&tensor_shape]
                {
                    for (std::uint32_t faces_remaining = tensor_shape.num_faces_c_dim; faces_remaining > 0; faces_remaining--)
                    {
                        for (std::uint32_t p = 0; p < fid_count - 1; p++)
                        {
                            hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0));
                        }
                        hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0));

                        for (std::uint32_t p = 0; p < fid_count - 1; p++)
                        {
                            hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 8));
                        }
                        if (faces_remaining == 1)
                        {
                            hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod3, 8));
                        }
                        else
                        {
                            hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_AB, hal::AddressModifier::AddrMod2, 8));
                        }
                    }
                });

            hal::mop::program(
                hal::mop::loop(tensor_shape.num_faces_r_dim, hal::mop::loop(1, hal::replay::get_operation(replay_range)), hal_lib::setrwc_clr_ab_b));
        }
    }
    else if constexpr (high_fidelity)
    {
        constexpr std::uint32_t inner_loop_len = to_underlying(math_fidelity);
        constexpr std::uint16_t dst            = (dim == ReduceDim::REDUCE_SCALAR) ? 4 : 0;

        // Always GAPOOL, as production. Production also sets the last-inner-loop op (MopCfg word 8) to the ADDR_MOD_0
        // GAPOOL; with an outer count of 1 the expander never issues it, and the HAL rejects that patch, so word 8 keeps
        // the ADDR_MOD_1 GAPOOL.
        hal::mop::program(
            hal::mop::loop(1, hal::mop::loop(inner_loop_len, hal_lib::reduce_pool(PoolType::SUM, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, dst)))
                .patch(hal::mop::last_outer, hal_lib::reduce_pool(PoolType::SUM, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, dst)));
    }
}

/**
 * @brief Perform a reduction on the math thread, pooling faces into the destination register.
 *
 * REDUCE_ROW SUM/AVG uses MVMUL to multiply each face row by a column-scaler in SrcA, producing the reduced
 * column directly in dest; MAX pools each face row then transposes the result into dest via SrcB.
 * REDUCE_COL pools down rows of faces; REDUCE_SCALAR pools all faces then transposes the partial result
 * into a single column for a final pool.
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam dim: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam is_int_fpu_en: Enable integer FPU datapath (casts int32 dest datums to int8 before moving to SrcB).
 * @param dst_index: Tile index into the destination register.
 * @param tensor_shape: Tensor shape describing tile dimensions.
 * @note Call @ref _llk_math_reduce_init_ with matching template args before this
 *       function, and @ref _llk_math_reduce_uninit_ after it to restore modified state.
 */
template <PoolType type, ReduceDim dim, bool is_fp32_dest_acc_en, MathFidelity math_fidelity, bool is_int_fpu_en = false>
inline void _llk_math_reduce_(const std::uint32_t dst_index, const ckernel::TensorShape tensor_shape)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_reduce_", tensor_shape);

    // Supported narrow tiles per BH Tiny Tile Summary: [16]x16 (num_faces=1) and [32]x16 (num_faces=2) only
    LLK_ASSERT(
        !((tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim) /* narrow_tile */ && tensor_shape.total_num_faces() == 4),
        "Reduce narrow tile requires num_faces 1 or 2; num_faces=4 is full-width 32x32");

    namespace rwc  = hal::counters::rwc;
    namespace move = hal::move;

    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr (dim == ReduceDim::REDUCE_ROW)
    {
        const bool is_narrow_tile = tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim;

        if constexpr (type == PoolType::MAX)
        {
            reduce_row_pool_all_faces<type, high_fidelity>(tensor_shape.num_faces_c_dim);
            reduce_row_perform_transpose<is_int_fpu_en>();

            if (tensor_shape.num_faces_r_dim > 1)
            {
                reduce_row_advance_dest(is_narrow_tile);
                reduce_row_pool_all_faces<type, high_fidelity>(tensor_shape.num_faces_c_dim);
                reduce_row_perform_transpose<is_int_fpu_en>();
            }
            rwc::set<rwc::MathCounter {.src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0)}>();
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_COL)
    {
        for (std::uint32_t row_num = 0; row_num < tensor_shape.num_faces_r_dim; row_num++)
        {
            // Just pool
            reduce_pool_op<type, high_fidelity, p_setrwc::CLR_NONE, 0>();
            if (tensor_shape.num_faces_c_dim > 1)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(8)}>();
                rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(8), .flip = rwc::Src::A | rwc::Src::B}>();

                reduce_pool_op<type, high_fidelity, p_setrwc::CLR_NONE, 0>();
            }
            // Reset Dest Counter
            rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_SCALAR)
    {
        for (std::uint32_t face_num = 0; face_num < static_cast<std::uint32_t>(tensor_shape.total_num_faces() - 1); face_num++)
        {
            // Wait and pool
            reduce_pool_op<type, high_fidelity, p_setrwc::CLR_AB, 4>();
        }
        // Wait and pool
        reduce_pool_op<type, high_fidelity, p_setrwc::CLR_NONE, 4>();

        // Need row in dest as column in src A
        // The CR_D bit has no effect without SET_D, so the HAL leaves it out.
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0)}>();

        // copy over from dest to B and do transpose
        // use rows 16 - 31 in src B as scratch
        hal::fpu::MatrixUnit.transfer<move::Transfer<move::Dst, move::SrcB> {
            .from_row         = move::face(0).row(4),
            .to_row           = move::face(1).row(0),
            .number_of_rows   = move::rows::One,
            .address_modifier = hal::AddressModifier::AddrMod0}>();
        (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();
        hal::tensix_registers::SrcB.transpose();
        // gate math instructions until src B has been updated
        (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();
        // copy over all 16 rows from B to A
        // SrcB face 1 -> SrcA face 0: four MOVB2A
        hal_lib::move<move::Span<move::SrcB, move::SrcA> {
            .from_row = move::face(1).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = hal::AddressModifier::AddrMod0}>();
        // gate math instructions until src A has been updated by MOV instructions
        (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();
        // Zero out scratch in dest
        hal::tensix_registers::Dst.mark_invalid<hal::tensix_registers::DstMarkInvalid {
            .scope            = hal::tensix_registers::ZeroScope::SingleRow,
            .index            = 4,
            .width            = hal::tensix_registers::DestWidth::Bits16,
            .address_modifier = hal::AddressModifier::AddrMod0}>();

        if constexpr (type == PoolType::MAX)
        {
            constexpr hal::Operation gmpool = hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_AB, hal::AddressModifier::AddrMod0, 0);
            hal::run(gmpool);
        }
        else
        {
            if constexpr (high_fidelity)
            {
                constexpr hal::Operation gapool_phase = hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0);
                for (std::uint32_t i = 0; i < to_underlying(math_fidelity) - 1; i++)
                {
                    hal::run(gapool_phase);
                }
            }
            constexpr hal::Operation gapool_last = hal_lib::reduce_pool(type, p_setrwc::CLR_AB, hal::AddressModifier::AddrMod0, 0);
            hal::run(gapool_last);
        }
    }
}

/**
 * @brief Program address mod registers for the reduce operation.
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam dim: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param tensor_shape: Tile shape determining dest stride for REDUCE_ROW.
 */
template <PoolType type, ReduceDim dim, MathFidelity math_fidelity>
inline void reduce_configure_addrmod(const ckernel::TensorShape& tensor_shape)
{
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    namespace addr_mod = hal_lib::addr_mod;

    if constexpr (dim == ReduceDim::REDUCE_ROW && type != PoolType::MAX)
    {
        if (tensor_shape.total_num_faces() == 4)
        {
            constexpr addr_mod::Math step_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
            constexpr addr_mod::Math skip_24_rows {.srcb = {.incr = 24}, .dest = {.incr = 24}};
            constexpr addr_mod::Math next_srca_face_rewind_srcb_dest {.srca = {.incr = 16}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
            constexpr addr_mod::Math rewind_all_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = high_fidelity ? 1u : 0u}};
            addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod1, skip_24_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_rewind_srcb_dest>();
            addr_mod::set<hal::AddressModifier::AddrMod3, rewind_all_next_fidelity>();
        }
        else
        {
            if constexpr (high_fidelity)
            {
                constexpr addr_mod::Math next_fidelity_phase {.fidelity = {.incr = 1}};
                addr_mod::set<hal::AddressModifier::AddrMod0, next_fidelity_phase>();
            }

            constexpr addr_mod::Math next_8_srcb_rows_reset_fidelity {.srcb = {.incr = 8}, .fidelity = {.clr = 1}};
            constexpr addr_mod::Math rewind_srcb_reset_fidelity {.srcb = {.cr = 1}, .fidelity = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod1, next_8_srcb_rows_reset_fidelity>();
            addr_mod::set<hal::AddressModifier::AddrMod2, rewind_srcb_reset_fidelity>();

            if (tensor_shape.num_faces_c_dim == 2)
            {
                constexpr addr_mod::Math rewind_srcb_next_dest_block {.srcb = {.cr = 1}, .dest = {.incr = 32}, .fidelity = {.clr = 1}};
                addr_mod::set<hal::AddressModifier::AddrMod3, rewind_srcb_next_dest_block>();
            }
            else
            {
                constexpr addr_mod::Math rewind_srcb_next_dest_block {.srcb = {.cr = 1}, .dest = {.incr = 16}, .fidelity = {.clr = 1}};
                addr_mod::set<hal::AddressModifier::AddrMod3, rewind_srcb_next_dest_block>();
            }
        }
    }
    else
    {
        constexpr addr_mod::Math reset_fidelity {.fidelity = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod0, reset_fidelity>();

        if constexpr (type == PoolType::MAX)
        {
            constexpr addr_mod::Math step_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
            addr_mod::set<hal::AddressModifier::AddrMod1, step_rows>();
        }
        else if constexpr (high_fidelity)
        {
            constexpr addr_mod::Math next_fidelity_phase {.fidelity = {.incr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod1, next_fidelity_phase>();
        }
    }
}

/**
 * @brief Configure the math (FPU) thread for a reduce operation: programs address mods and the MOP.
 *
 * @tparam type: Pooling op, values = <SUM/AVG/MAX>
 * @tparam dim: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param tensor_shape: Tile shape describing tile dimensions.
 * @note Call @ref _llk_math_reduce_ with matching template args after this function,
 *       and @ref _llk_math_reduce_uninit_ after the last reduce to restore modified state.
 */
template <PoolType type, ReduceDim dim, bool is_fp32_dest_acc_en, MathFidelity math_fidelity>
inline void _llk_math_reduce_init_(const ckernel::TensorShape& tensor_shape)
{
    // There is no min-pool instruction - the FPU has GMPOOL (max) and GAPOOL (average/sum).
    static_assert(
        type != PoolType::MIN,
        "The FPU reduce has no MIN: the hardware provides GMPOOL (max) and GAPOOL (average) only. "
        "Use the SFPU reduce instead (ckernel_sfpu_reduce.h::calculate_reduce).");

    reduce_configure_addrmod<type, dim, math_fidelity>(tensor_shape);
    reduce_configure_mop<type, dim, math_fidelity>(tensor_shape);

    namespace cfg = hal::cfg;

    // The whole word, both disable bits
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());

    hal_lib::reset_counters_abd_f();

    // Establish the operand-driven DEFAULT zero-flag state before the reduce's GMPOOLs, mirroring
    // _llk_math_matmul_init_ / _llk_math_eltwise_binary_init_. A preceding copy_init that left
    // PRESERVE (keep denormals) would otherwise leak "keep" into the pool GMPOOL — harmless on HW
    // when fp32 DEST accumulation is enabled (the flag is ignored), but a real invariant violation.
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Uninitialize after a reduce operation, undoing any init/execute-time workarounds.
 *
 * @note Reverses @ref _llk_math_reduce_init_
 */
inline void _llk_math_reduce_uninit_()
{
}
