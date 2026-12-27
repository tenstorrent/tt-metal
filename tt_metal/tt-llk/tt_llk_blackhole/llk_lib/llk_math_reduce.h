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
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

namespace hal_lib
{

// A p_setrwc::CLR_* clear mode as an FPU source release; the two share one encoding.
constexpr hal::fpu::SourceRelease reduce_release(const std::uint32_t clear_mode)
{
    return static_cast<hal::fpu::SourceRelease>(clear_mode);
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
inline constexpr std::uint32_t setrwc_clr_ab_abd =
    rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}.operation();

} // namespace hal_lib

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
    namespace move   = hal::move;
    namespace rwc    = hal::counters::rwc;
    namespace replay = hal::replay;
    namespace tr     = hal::tensix_registers;

    constexpr bool high_fidelity = is_high_fidelity(math_fidelity) && type != PoolType::MAX;
    constexpr std::uint32_t replay_start = ckernel::math::replay_buf_offset;

    if constexpr (dim == ReduceDim::REDUCE_ROW && type != PoolType::MAX)
    {
        constexpr std::uint32_t replay_buf_len = 8;
        constexpr std::uint32_t inner_loops    = high_fidelity ? to_underlying(math_fidelity) : 1;
        const std::uint32_t num_faces          = tensor_shape.total_num_faces();

        replay::record<replay::BufferRange {replay_start, replay_buf_len}>(
            []
            {
                // [0..7]: 4 faces, [4..7]: 2 faces, [6..7]: 1 face
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_mvmul(p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod3, 0 /*dst*/));
            });

        const replay::BufferRange faces {replay_start + replay_buf_len - num_faces * 2 /*start*/, num_faces * 2 /*count*/};
        hal::mop::program(hal::mop::loop(1 /*count*/, hal::mop::loop(inner_loops, replay::get_operation(faces)), hal_lib::setrwc_clr_ab_abd_f));
    }
    else if constexpr (dim == ReduceDim::REDUCE_ROW && type == PoolType::MAX)
    {
        const std::uint32_t num_faces = tensor_shape.total_num_faces();

        constexpr std::uint32_t gmpool_buf_len    = 4;
        constexpr std::uint32_t transpose_buf_len = 8;

        const std::uint32_t gmpool_offset = replay_start + (tensor_shape.num_faces_r_dim > 1 ? 0 : 4 - num_faces);

        replay::record<replay::BufferRange {replay_start, gmpool_buf_len + transpose_buf_len}>(
            []
            {
                // [0..3]: 4 faces, [0..1]: 2 row faces, [2..3]: 2 column faces
                hal::run(hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0 /*dst*/));
                hal::run(hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/));
                hal::run(hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 0 /*dst*/));

                // Pooled row through SrcB rows 16-31, transposed, then added into Dest through a zeroed SrcA.
                constexpr move::Transfer<move::Dst, move::SrcB> dest_row0_to_srcb_row16 {
                    .from_row         = move::face(0).row(0),
                    .to_row           = move::face(1).row(0),
                    .number_of_rows   = move::rows::One,
                    .address_modifier = hal::AddressModifier::AddrMod4};
                hal::fpu::MatrixUnit.transfer<dest_row0_to_srcb_row16>();
                tr::SrcB.transpose();
                hal::fpu::MatrixUnit.transfer<dest_row0_to_srcb_row16>();
                rwc::set<rwc::MathCounter {.src_b = rwc::AdvanceAndReset(8)}>();
                rwc::set<rwc::MathCounter {.src_b = rwc::AdvanceAndReset(8)}>();
                tr::SrcA.zero_out();
                constexpr hal::fpu::Eltwise add_srcb {
                    .operation        = hal::fpu::EltwiseOperation::Add,
                    .broadcast        = hal::fpu::SrcBBroadcast::None,
                    .dest_write       = hal::fpu::DestWriteMode::Overwrite,
                    .address_modifier = hal::AddressModifier::AddrMod3,
                    .dest_row_offset  = 0,
                    .release          = hal::fpu::SourceRelease::None};
                hal::fpu::MatrixUnit.eltwise<add_srcb>();
                constexpr hal::fpu::Eltwise add_srcb_last {
                    .operation        = hal::fpu::EltwiseOperation::Add,
                    .broadcast        = hal::fpu::SrcBBroadcast::None,
                    .dest_write       = hal::fpu::DestWriteMode::Overwrite,
                    .address_modifier = hal::AddressModifier::AddrMod5,
                    .dest_row_offset  = 0,
                    .release          = hal::fpu::SourceRelease::None};
                hal::fpu::MatrixUnit.eltwise<add_srcb_last>();
            });

        const std::uint32_t gmpool    = replay::get_operation(replay::BufferRange {gmpool_offset, num_faces});
        constexpr std::uint32_t transpose = replay::get_operation<replay::BufferRange {replay_start + gmpool_buf_len, transpose_buf_len}>();
        if (tensor_shape.num_faces_r_dim > 1)
        {
            hal::mop::program(hal::mop::loop(1 /*count*/, hal::mop::loop(1 /*count*/, gmpool, transpose), transpose, hal_lib::setrwc_clr_ab_abd));
        }
        else
        {
            hal::mop::program(hal::mop::loop(1 /*count*/, hal::mop::loop(1 /*count*/, gmpool, transpose), hal_lib::setrwc_clr_ab_abd));
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_COL && type != PoolType::MAX)
    {
        constexpr std::uint32_t phases = high_fidelity ? to_underlying(math_fidelity) : 1;
        const std::uint32_t num_faces  = tensor_shape.total_num_faces();

        replay::record<replay::BufferRange {replay_start, 4 * phases}>(
            []
            {
                // One face per group: the earlier fidelity phases, then the face's last phase with its step.
                const auto pool_face = [](const hal::AddressModifier last_addr_mod)
                {
                    for (std::uint32_t fid = 0; fid < phases - 1; fid++)
                    {
                        hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod3, 0 /*dst*/));
                    }
                    hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, last_addr_mod, 0 /*dst*/));
                };
                pool_face(hal::AddressModifier::AddrMod0);
                pool_face(hal::AddressModifier::AddrMod1);
                pool_face(hal::AddressModifier::AddrMod0);
                pool_face(hal::AddressModifier::AddrMod2);
            });

        const replay::BufferRange faces {replay_start + (4 - num_faces) * phases /*start*/, num_faces * phases /*count*/};
        hal::mop::program(hal::mop::loop(1 /*count*/, hal::mop::loop(1 /*count*/, replay::get_operation(faces)), hal_lib::setrwc_clr_ab_abd_f));
    }
    else if constexpr (dim == ReduceDim::REDUCE_SCALAR)
    {
        constexpr std::uint32_t phases         = high_fidelity ? to_underlying(math_fidelity) : 1;
        constexpr std::uint32_t transpose_len  = 7;
        constexpr std::uint32_t final_pool_len = phases;
        const std::uint32_t num_faces          = tensor_shape.total_num_faces();

        replay::record<replay::BufferRange {replay_start, phases + transpose_len + final_pool_len}>(
            []
            {
                for (std::uint32_t fid = 0; fid < phases - 1; fid++)
                {
                    hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 4 /*dst*/));
                }
                hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 4 /*dst*/));

                // transpose pooled row to column in SrcA
                hal::fpu::MatrixUnit.transfer<move::Transfer<move::Dst, move::SrcB> {
                    .from_row         = move::face(0).row(4),
                    .to_row           = move::face(1).row(0),
                    .number_of_rows   = move::rows::One,
                    .address_modifier = hal::AddressModifier::AddrMod0}>();
                tr::SrcB.transpose();
                // SrcB face 1 -> SrcA face 0: four MOVB2A
                hal_lib::move<move::Span<move::SrcB, move::SrcA> {
                    .from_row = move::face(1).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = hal::AddressModifier::AddrMod0}>();
                tr::Dst.mark_invalid<tr::DstMarkInvalid {
                    .scope = tr::ZeroScope::SingleRow, .index = 4, .width = tr::DestWidth::Bits16, .address_modifier = hal::AddressModifier::AddrMod0}>();

                // final pool with unrolled fidelity
                for (std::uint32_t fid = 0; fid < phases - 1; fid++)
                {
                    hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0 /*dst*/));
                }
                hal::run(hal_lib::reduce_pool(type, p_setrwc::CLR_AB, hal::AddressModifier::AddrMod0, 0 /*dst*/));
            });

        constexpr std::uint32_t pool_faces       = replay::get_operation<replay::BufferRange {replay_start, phases}>();
        constexpr std::uint32_t transpose_and_pool = replay::get_operation<replay::BufferRange {replay_start + phases, transpose_len + final_pool_len}>();
        constexpr std::uint32_t rewind_ab        = rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0)}.operation();
        hal::mop::program(hal::mop::loop(1 /*count*/, hal::mop::loop(num_faces, pool_faces), rewind_ab, transpose_and_pool));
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
 * @tparam is_int_fpu_en: Must be false for MAX REDUCE_ROW, the MOP based reduce has no int32 to int8 cast.
 * @param dst_index: Tile index into the destination register.
 * @param tensor_shape: Tensor shape describing tile dimensions.
 * @note Call @ref _llk_math_reduce_init_ with matching template args before this
 *       function, and @ref _llk_math_reduce_uninit_ after it to restore modified state.
 */
template <PoolType type, ReduceDim dim, bool is_fp32_dest_acc_en, MathFidelity math_fidelity, bool is_int_fpu_en = false>
inline void _llk_math_reduce_(const std::uint32_t dst_index, const ckernel::TensorShape tensor_shape)
{
    static_assert(
        !is_int_fpu_en || type != PoolType::MAX || dim != ReduceDim::REDUCE_ROW,
        "Integer MAX REDUCE_ROW requires an int32 to int8 cast, which the Blackhole reduce MOP does not implement");

    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_reduce_", tensor_shape);

    // Supported narrow tiles per BH Tiny Tile Summary: [16]x16 (num_faces=1) and [32]x16 (num_faces=2) only
    LLK_ASSERT(
        !((tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim) /* narrow_tile */ && tensor_shape.total_num_faces() == 4),
        "Reduce narrow tile requires num_faces 1 or 2; num_faces=4 is full-width 32x32");

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    if constexpr (type == PoolType::MAX && dim == ReduceDim::REDUCE_ROW)
    {
        ckernel::math::_configure_elw_zero_flag_state_();
    }
    // This must stay outside the MOP because sparse SDPA expects the math MOP and replay to stay the same, just to avoid one init
    if constexpr (dim == ReduceDim::REDUCE_COL && type == PoolType::MAX)
    {
        namespace rwc = hal::counters::rwc;

        static constexpr hal::Operation gmpool_step = hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod0, 0 /*dst*/);
        static constexpr hal::Operation gmpool_next_row =
            hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0 /*dst*/);
        static constexpr hal::Operation gmpool_last = hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod2, 0 /*dst*/);

        const std::uint32_t num_faces = tensor_shape.total_num_faces();
        if (num_faces == 4)
        {
            hal::run(gmpool_step);
            hal::run(gmpool_next_row);
            hal::run(gmpool_step);
        }
        else if (num_faces == 2)
        {
            hal::run(gmpool_step);
        }
        hal::run(gmpool_last);
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B, .clear_fidelity = true}>();
        return;
    }
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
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
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity) && type != PoolType::MAX;

    namespace addr_mod = hal_lib::addr_mod;

    if constexpr (dim == ReduceDim::REDUCE_ROW && type != PoolType::MAX)
    {
        constexpr addr_mod::Math step_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
        addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();

        if (tensor_shape.total_num_faces() == 4)
        {
            constexpr addr_mod::Math skip_24_rows {.srcb = {.incr = 24}, .dest = {.incr = 24}};
            constexpr addr_mod::Math next_srca_face_rewind_srcb_dest {.srca = {.incr = 16}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod1, skip_24_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_rewind_srcb_dest>();
        }
        else if (tensor_shape.num_faces_c_dim == 2)
        {
            // [16,32]: the second face is the right half of the same rows, so it accumulates into the same dest rows
            constexpr addr_mod::Math next_srcb_rows_rewind_dest {.srcb = {.incr = 8}, .dest = {.cr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod1, next_srcb_rows_rewind_dest>();
        }
        else if (tensor_shape.num_faces_r_dim == 2)
        {
            // [32,16]: the second face is the next 16 rows, so dest keeps advancing
            addr_mod::set<hal::AddressModifier::AddrMod1, step_rows>();
        }
        // [16,16] (1 face) replays only the ADDR_MOD_0 / ADDR_MOD_3 pair, so ADDR_MOD_1 is unused

        constexpr addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = high_fidelity ? 1u : 0u}};
        addr_mod::set<hal::AddressModifier::AddrMod3, rewind_all_next_fidelity>();
    }
    else if constexpr (dim == ReduceDim::REDUCE_ROW && type == PoolType::MAX)
    {
        constexpr addr_mod::Math rewind_all {.srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1, .cr = 1}};

        if (tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim)
        {
            constexpr addr_mod::Math next_face_rows {.srca = {.incr = 16}, .dest = {.incr = 16}};
            addr_mod::set<hal::AddressModifier::AddrMod0, next_face_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod1, rewind_all>();
        }
        else
        {
            constexpr addr_mod::Math next_srca_face {.srca = {.incr = 16}};
            constexpr addr_mod::Math next_srca_face_next_dest_row {.srca = {.incr = 16}, .dest = {.incr = 32}};
            addr_mod::set<hal::AddressModifier::AddrMod0, next_srca_face>();
            addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_next_dest_row>();
        }

        constexpr addr_mod::Math step_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
        constexpr addr_mod::Math hold {};
        addr_mod::set<hal::AddressModifier::AddrMod2, rewind_all>();
        addr_mod::set<hal::AddressModifier::AddrMod3, step_rows>();
        addr_mod::set<hal::AddressModifier::AddrMod4, hold>();

        if (tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim)
        {
            constexpr addr_mod::Math rewind_srcb_step_dest {.srcb = {.clr = 1}, .dest = {.incr = 8}};
            addr_mod::set<hal::AddressModifier::AddrMod5, rewind_srcb_step_dest>();
        }
        else
        {
            constexpr addr_mod::Math rewind_srcb_skip_dest {.srcb = {.clr = 1}, .dest = {.incr = 24}};
            addr_mod::set<hal::AddressModifier::AddrMod5, rewind_srcb_skip_dest>();
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_COL)
    {
        if (tensor_shape.num_faces_c_dim > 1)
        {
            constexpr addr_mod::Math next_face_reset_fidelity {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.incr = 16}, .fidelity = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod0, next_face_reset_fidelity>();
        }
        else
        {
            constexpr addr_mod::Math next_src_face_reset_fidelity {.srca = {.incr = 16}, .srcb = {.incr = 16}, .fidelity = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod0, next_src_face_reset_fidelity>();
        }

        constexpr addr_mod::Math next_src_face_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.cr = 1}, .fidelity = {.clr = 1}};
        constexpr addr_mod::Math rewind_all_reset_fidelity {.srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        constexpr addr_mod::Math next_fidelity_phase {.fidelity = {.incr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod1, next_src_face_rewind_dest>();
        addr_mod::set<hal::AddressModifier::AddrMod2, rewind_all_reset_fidelity>();
        addr_mod::set<hal::AddressModifier::AddrMod3, next_fidelity_phase>();
    }
    else if constexpr (dim == ReduceDim::REDUCE_SCALAR)
    {
        constexpr addr_mod::Math reset_fidelity {.fidelity = {.clr = 1}};
        constexpr addr_mod::Math next_fidelity_phase {.fidelity = {.incr = 1}};
        constexpr addr_mod::Math next_srca_face_reset_fidelity {.srca = {.incr = 16}, .fidelity = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod0, reset_fidelity>();
        addr_mod::set<hal::AddressModifier::AddrMod1, next_fidelity_phase>();
        addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_reset_fidelity>();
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
    static_assert(
        type != PoolType::PROD,
        "The FPU reduce has no PROD: GAPOOL/GMPOOL have no product variant. "
        "Use the SFPU reduce instead (ckernel_sfpu_reduce.h::calculate_reduce with REDUCE_SCALAR).");

    reduce_configure_addrmod<type, dim, math_fidelity>(tensor_shape);
    reduce_configure_mop<type, dim, math_fidelity>(tensor_shape);

    hal_lib::enable_src_dvalid_clear();

    hal_lib::reset_counters_abd_f();

    // Max row reduce transposes through MOVD2B and ELWADD, and the ELWADD needs the Src zero flag clear. MOVD2B
    // writes SrcB with a real exponent, so the flag zeroes only true zeros there.
    // All other reduces use the default flag, so a previous copy init cannot leak into the pooling.
    if constexpr (type == PoolType::MAX && dim == ReduceDim::REDUCE_ROW)
    {
        ckernel::math::_configure_elw_zero_flag_state_();
    }
    else
    {
        ckernel::math::_configure_default_zero_flag_state_();
    }
}

/**
 * @brief Uninitialize after a reduce operation, undoing any init/execute-time workarounds.
 *
 * @note Reverses @ref _llk_math_reduce_init_
 */
inline void _llk_math_reduce_uninit_()
{
    // Restore the operand-driven baseline for the currently configured formats.
    ckernel::math::_configure_default_zero_flag_state_();
}
