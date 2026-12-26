// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../llk_unpack_AB_matmul.h"
#include "llk_matmul_config.h"

/**
 * @brief Dedicated lightweight unpack init for 1x1 single-tile matmul (SyncHalf and SyncFull).
 *
 * Programs only within-face transpose (Haloize_mode) and per-unpacker ADC counters (Z/W reset + X start/end).
 * Skips replay buffer recording, MOP programming, KT_DIM, Scratch::val, and InDataFormat MMIO reads because
 * @ref _llk_unpack_AB_matmul_1x1_ issues direct UNPACR transfers without a MOP.
 *
 * @tparam PartialFaceA: -1 = derive from in1_tensor_shape at runtime, 0 = full face, 1 = partial face (SrcA / in1).
 * @tparam PartialFaceB: -1 = derive from in0_tensor_shape at runtime, 0 = full face, 1 = partial face (SrcB / in0).
 * @param transpose: Nonzero to enable within-face (16x16) transpose for SrcA.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB).
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 */
template <int PartialFaceA = -1, int PartialFaceB = -1>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_1x1_init_(
    const std::uint32_t transpose               = 0,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    static_assert(PartialFaceA >= -1 && PartialFaceA <= 1, "PartialFaceA must be -1 (runtime), 0 (full), or 1 (partial)");
    static_assert(PartialFaceB >= -1 && PartialFaceB <= 1, "PartialFaceB must be -1 (runtime), 0 (full), or 1 (partial)");
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_1x1_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_1x1_init_", in1_tensor_shape);

    const std::uint32_t unpA_face_r_dim = in1_tensor_shape.face_r_dim;
    const std::uint32_t unpB_face_r_dim = in0_tensor_shape.face_r_dim;
    const std::uint32_t unpA_num_faces  = in1_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces  = in0_tensor_shape.total_num_faces();

    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");
    LLK_ASSERT(!(unpA_num_faces == 1 && unpB_num_faces == 1), "16x16 by 16x16 matmul is not supported");

    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(transpose);

    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    if constexpr (PartialFaceA == 1)
    {
        LLK_ASSERT(ckernel::matmul_unpack_face_by_face(in1_tensor_shape), "PartialFaceA==1 requires partial-face in1");
        hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
    }
    else if constexpr (PartialFaceA == 0)
    {
        LLK_ASSERT(!ckernel::matmul_unpack_face_by_face(in1_tensor_shape), "PartialFaceA==0 requires full-face in1");
        const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in1_tensor_shape))
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
        }
        else
        {
            const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
        }
    }

    if constexpr (PartialFaceB == 1)
    {
        LLK_ASSERT(ckernel::matmul_unpack_face_by_face(in0_tensor_shape), "PartialFaceB==1 requires partial-face in0");
        hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
    }
    else if constexpr (PartialFaceB == 0)
    {
        LLK_ASSERT(!ckernel::matmul_unpack_face_by_face(in0_tensor_shape), "PartialFaceB==0 requires full-face in0");
        const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in0_tensor_shape))
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
        }
        else
        {
            const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
        }
    }
}

/**
 * @brief Dedicated direct-UNPACR execute for 1x1 single-tile matmul (SyncHalf and SyncFull).
 *
 * Bypasses MOP launch, t-loop, reuse_a branching, and TMP_LO multiply completely. Must be paired with
 * @ref _llk_unpack_AB_matmul_1x1_init_ (or @ref _llk_unpack_AB_matmul_init_) and @ref _llk_math_matmul_1x1_.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, int PartialFaceA = -1, int PartialFaceB = -1>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_1x1_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    static_assert(PartialFaceA >= -1 && PartialFaceA <= 1, "PartialFaceA must be -1 (runtime), 0 (full), or 1 (partial)");
    static_assert(PartialFaceB >= -1 && PartialFaceB <= 1, "PartialFaceB must be -1 (runtime), 0 (full), or 1 (partial)");
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_1x1_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_1x1_", in1_tensor_shape);

    namespace sync = hal::sync;

    const hal::cfg::StateBank bank = hal::cfg::state_bank();

    std::uint32_t offset_address_a = tile_size_a * tile_index_a;
    std::uint32_t offset_address_b = tile_size_b * tile_index_b;
    if constexpr (kernel_broadcast_a > 0)
    {
        offset_address_a = tile_size_a * (tile_index_a % kernel_broadcast_a);
    }
    if constexpr (kernel_broadcast_b > 0)
    {
        offset_address_b = tile_size_b * (tile_index_b % kernel_broadcast_b);
    }

    const std::uint32_t address_a = base_address_a + offset_address_a;
    const std::uint32_t address_b = base_address_b + offset_address_b;

    hal_lib::wait_for_next_context(2);

    // Note: address_b (in1 -> SrcA) goes to SEC0, address_a (in0 -> SrcB) goes to SEC1 for matmul.
    _llk_unpack_configure_addresses_(address_b, address_a, bank);

    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    if constexpr (PartialFaceB == 1)
    {
        hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
    }
    else if constexpr (PartialFaceB == 0)
    {
        hal::run(hal_lib::MatmulUnpackB::tile);
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in0_tensor_shape))
        {
            hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
        }
        else
        {
            hal::run(hal_lib::MatmulUnpackB::tile);
        }
    }

    if constexpr (PartialFaceA == 1)
    {
        hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
    }
    else if constexpr (PartialFaceA == 0)
    {
        hal::run(hal_lib::MatmulUnpackA::tile);
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in1_tensor_shape))
        {
            hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
        }
        else
        {
            hal::run(hal_lib::MatmulUnpackA::tile);
        }
    }

    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
    hal_lib::switch_config_context(unp_cfg_context);
}

namespace hal_lib
{

template <int PartialFaceA, int PartialFaceB>
inline __attribute__((always_inline)) void matmul_unpack_program_haloize_and_adc(
    const std::uint32_t transpose, const ckernel::TensorShape in0_tensor_shape, const ckernel::TensorShape in1_tensor_shape)
{
    const std::uint32_t unpA_face_r_dim = in1_tensor_shape.face_r_dim;
    const std::uint32_t unpB_face_r_dim = in0_tensor_shape.face_r_dim;
    const std::uint32_t unpA_num_faces  = in1_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces  = in0_tensor_shape.total_num_faces();

    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");
    LLK_ASSERT(!(unpA_num_faces == 1 && unpB_num_faces == 1), "16x16 by 16x16 matmul is not supported");

    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(transpose);
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    if constexpr (PartialFaceA == 1)
    {
        hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
    }
    else if constexpr (PartialFaceA == 0)
    {
        const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in1_tensor_shape))
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
        }
        else
        {
            const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
        }
    }

    if constexpr (PartialFaceB == 1)
    {
        hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
    }
    else if constexpr (PartialFaceB == 0)
    {
        const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
    }
    else
    {
        if (ckernel::matmul_unpack_face_by_face(in0_tensor_shape))
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
        }
        else
        {
            const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
        }
    }
}

template <hal::unpack::Engine E, adc::Client C, std::uint32_t Unpacker, std::uint32_t TileSizeGpr, bool KernelBroadcast, bool UseCfgShiftMask, int PartialFace>
inline __attribute__((always_inline)) void matmul_unpack_record_stream_mop(const bool runtime_partial_face)
{
    auto emit_replay_and_mop = [&](const bool partial_face) __attribute__((always_inline))
    {
        const std::uint32_t replay_buf_prog_len =
            KernelBroadcast ? (partial_face ? 8u : 2u) : (UseCfgShiftMask ? (partial_face ? 12u : 6u) : (partial_face ? 18u : 12u));
        const std::uint32_t replay_buf_run_len = replay_buf_prog_len / 2u;
        hal::replay::record(
            hal::replay::BufferRange {0 /*start*/, replay_buf_prog_len},
            [partial_face]
            {
                matmul_unpack_and_advance<E, C, Unpacker, 0 /*Cntx*/, TileSizeGpr, KernelBroadcast, UseCfgShiftMask>(partial_face);
                matmul_unpack_and_advance<E, C, Unpacker, 1 /*Cntx*/, TileSizeGpr, KernelBroadcast, UseCfgShiftMask>(partial_face);
            });
        hal::mop::program(hal::mop::foreach_mask_bit(
            hal::mop::if_clear(hal::replay::get_operation(hal::replay::BufferRange {0 /*start*/, replay_buf_run_len})),
            hal::mop::otherwise(hal::replay::get_operation(hal::replay::BufferRange {replay_buf_run_len /*start*/, replay_buf_run_len}))));
    };

    if constexpr (PartialFace == 1)
    {
        emit_replay_and_mop(true);
    }
    else if constexpr (PartialFace == 0)
    {
        emit_replay_and_mop(false);
    }
    else
    {
        emit_replay_and_mop(runtime_partial_face);
    }
}

} // namespace hal_lib

/**
 * @brief Compile-time specialized unpack init for Blackhole block matmul.
 *
 * Resolves reuse_a, CFGSHIFTMASK policy, partial-face flags, and 1x1 delegation at compile time via
 * @ref select_bh_matmul_strategy, eliminating runtime branches, InDataFormat MMIO reads (when formats are known),
 * and dead replay-recording code.
 */
template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_block_init_(
    const std::uint32_t transpose               = Cfg.transpose ? 1u : 0u,
    const std::uint32_t kt_dim                  = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape)
{
    constexpr ckernel::BhMatmulStrategy S = ckernel::select_bh_matmul_strategy<Cfg>();
    constexpr int PartialFaceA            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in1_shape) ? 1 : 0);
    constexpr int PartialFaceB            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in0_shape) ? 1 : 0);

    const ckernel::TensorShape eff_in0 = Cfg.runtime_shapes ? in0_tensor_shape : Cfg.in0_shape;
    const ckernel::TensorShape eff_in1 = Cfg.runtime_shapes ? in1_tensor_shape : Cfg.in1_shape;
    const std::uint32_t eff_transpose  = Cfg.runtime_transpose ? transpose : (Cfg.transpose ? 1u : 0u);

    if constexpr (S.is_1x1)
    {
        _llk_unpack_AB_matmul_1x1_init_<PartialFaceA, PartialFaceB>(eff_transpose, eff_in0, eff_in1);
        return;
    }

    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_init_", eff_in0);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_init_", eff_in1);

    hal_lib::matmul_unpack_program_haloize_and_adc<PartialFaceA, PartialFaceB>(eff_transpose, eff_in0, eff_in1);

    const bool rt_partial_a = Cfg.runtime_shapes ? ckernel::matmul_unpack_face_by_face(eff_in1) : (PartialFaceA == 1);
    const bool rt_partial_b = Cfg.runtime_shapes ? ckernel::matmul_unpack_face_by_face(eff_in0) : (PartialFaceB == 1);

    if constexpr (S.reuse_a)
    {
        static_assert(Cfg.kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
        auto program_cfgshift = [&]() __attribute__((always_inline))
        {
            hal_lib::matmul_unpack_record_stream_mop<
                hal::unpack::Engine::Unpacker0,
                hal_lib::adc::Client::Unpacker0,
                0 /*Unpacker*/,
                p_gpr_unpack::TILE_SIZE_A,
                Cfg.kernel_broadcast_b == 1,
                true /*UseCfgShiftMask*/,
                PartialFaceA>(rt_partial_a);
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
            hal::cfg::write<
                hal::cfg::Access::TensixCfgUnit,
                hal::cfg::Scratch::val,
                hal::cfg::Sec::S0,
                hal::cfg::GprTransferSize::Bits32,
                hal::cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
        };
        auto program_gpr = [&]() __attribute__((always_inline))
        {
            hal_lib::matmul_unpack_record_stream_mop<
                hal::unpack::Engine::Unpacker0,
                hal_lib::adc::Client::Unpacker0,
                0 /*Unpacker*/,
                p_gpr_unpack::TILE_SIZE_A,
                Cfg.kernel_broadcast_b == 1,
                false /*UseCfgShiftMask*/,
                PartialFaceA>(rt_partial_a);
        };

        if constexpr (S.cfgshiftmask_mode == ckernel::BhCfgShiftMaskMode::Enabled)
        {
            program_cfgshift();
        }
        else if constexpr (S.cfgshiftmask_mode == ckernel::BhCfgShiftMaskMode::Disabled)
        {
            program_gpr();
        }
        else
        {
            const bool shape_excl = Cfg.runtime_shapes && ((eff_in0.face_r_dim == 8u) || ((eff_in0.face_r_dim <= 4u) && (Cfg.ct_dim < 8u)));
            constexpr DstSync eff_sync =
                (Cfg.dst_sync == DstSync::SyncFull || Cfg.k_gt_1 || (Cfg.dst_fmt != DataFormat::Invalid && Cfg.dst_fmt != DataFormat::Float32))
                    ? DstSync::SyncFull
                    : DstSync::SyncHalf;
            const bool use_csm = !shape_excl && hal_lib::matmul_stream_uses_cfgshiftmask<eff_sync, true>(rt_partial_a);
            if (use_csm)
            {
                program_cfgshift();
            }
            else
            {
                program_gpr();
            }
        }
    }
    else
    {
        static_assert(Cfg.kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
        const std::uint32_t eff_kt = (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim;
        hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), LOWER_HALFWORD(eff_kt));

        auto program_cfgshift = [&]() __attribute__((always_inline))
        {
            hal_lib::matmul_unpack_record_stream_mop<
                hal::unpack::Engine::Unpacker1,
                hal_lib::adc::Client::Unpacker1,
                1 /*Unpacker*/,
                p_gpr_unpack::TMP_LO,
                Cfg.kernel_broadcast_a == 1,
                true /*UseCfgShiftMask*/,
                PartialFaceB>(rt_partial_b);
            hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
            hal::cfg::write<
                hal::cfg::Access::TensixCfgUnit,
                hal::cfg::Scratch::val,
                hal::cfg::Sec::S0,
                hal::cfg::GprTransferSize::Bits32,
                hal::cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TMP_LO>());
        };
        auto program_gpr = [&]() __attribute__((always_inline))
        {
            hal_lib::matmul_unpack_record_stream_mop<
                hal::unpack::Engine::Unpacker1,
                hal_lib::adc::Client::Unpacker1,
                1 /*Unpacker*/,
                p_gpr_unpack::TMP_LO,
                Cfg.kernel_broadcast_a == 1,
                false /*UseCfgShiftMask*/,
                PartialFaceB>(rt_partial_b);
        };

        if constexpr (S.cfgshiftmask_mode == ckernel::BhCfgShiftMaskMode::Enabled)
        {
            program_cfgshift();
        }
        else if constexpr (S.cfgshiftmask_mode == ckernel::BhCfgShiftMaskMode::Disabled)
        {
            program_gpr();
        }
        else
        {
            const bool shape_excl = Cfg.runtime_shapes && ((eff_in0.face_r_dim == 8u) || ((eff_in0.face_r_dim <= 4u) && (Cfg.ct_dim < 8u)));
            const bool use_csm    = !shape_excl && hal_lib::matmul_stream_uses_cfgshiftmask<DstSync::SyncFull, false>(rt_partial_b);
            if (use_csm)
            {
                program_cfgshift();
            }
            else
            {
                program_gpr();
            }
        }
    }
}

/**
 * @brief Compile-time specialized unpack execute for Blackhole block matmul.
 *
 * Eliminates runtime reuse_a branching, eliminates the t-loop completely when t_dim == 1, emits compile-time
 * immediate MOP launches (with 0xffff context-1 mask when rut_dim > 8), strength-reduces per-t L1 addresses on
 * both SyncHalf and SyncFull, and skips per-call TMP_LO multiply when !reuse_a uses static CFGSHIFTMASK.
 */
template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_block_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim                  = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape)
{
    constexpr ckernel::BhMatmulStrategy S = ckernel::select_bh_matmul_strategy<Cfg>();
    constexpr int PartialFaceA            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in1_shape) ? 1 : 0);
    constexpr int PartialFaceB            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in0_shape) ? 1 : 0);

    const ckernel::TensorShape eff_in0 = Cfg.runtime_shapes ? in0_tensor_shape : Cfg.in0_shape;
    const ckernel::TensorShape eff_in1 = Cfg.runtime_shapes ? in1_tensor_shape : Cfg.in1_shape;

    if constexpr (S.is_1x1)
    {
        _llk_unpack_AB_matmul_1x1_<Cfg.kernel_broadcast_a, Cfg.kernel_broadcast_b, PartialFaceA, PartialFaceB>(
            base_address_a, base_address_b, tile_index_a, tile_index_b, tile_size_a, tile_size_b, eff_in0, eff_in1);
        return;
    }

    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_", eff_in0);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_", eff_in1);

    namespace sync                 = hal::sync;
    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    const std::uint32_t eff_kt     = (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim;

    if constexpr (!S.reuse_a && (S.cfgshiftmask_mode != ckernel::BhCfgShiftMaskMode::Enabled))
    {
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
    }

    auto run_t_step = [&](const std::uint32_t address_a, const std::uint32_t address_b) __attribute__((always_inline))
    {
        hal_lib::wait_for_next_context(2);
        _llk_unpack_configure_addresses_(address_b, address_a, bank);
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if constexpr (S.reuse_a)
        {
            if constexpr (PartialFaceB == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else if constexpr (PartialFaceB == 0)
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
            else
            {
                if (ckernel::matmul_unpack_face_by_face(eff_in0))
                {
                    hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
                }
                else
                {
                    hal::run(hal_lib::MatmulUnpackB::tile);
                }
            }
        }
        else
        {
            if constexpr (PartialFaceA == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else if constexpr (PartialFaceA == 0)
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
            else
            {
                if (ckernel::matmul_unpack_face_by_face(eff_in1))
                {
                    hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
                }
                else
                {
                    hal::run(hal_lib::MatmulUnpackA::tile);
                }
            }
        }

        // Compile-time immediate MOP launch (zero runtime bit-packing or stack reload; 0xffff mask for >8 tiles).
        if (unp_cfg_context == 0)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<S.rut_dim, 0, hal::mop::MaskHigh::Preset>();
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<S.rut_dim, S.ctx1_zmask, hal::mop::MaskHigh::Preset>();
        }

        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
        hal_lib::switch_config_context(unp_cfg_context);
    };

    if constexpr (S.t_dim == 1)
    {
        std::uint32_t offset_a = tile_size_a * tile_index_a;
        std::uint32_t offset_b = tile_size_b * tile_index_b;
        if constexpr (Cfg.kernel_broadcast_a > 0)
        {
            offset_a = tile_size_a * (tile_index_a % Cfg.kernel_broadcast_a);
        }
        if constexpr (Cfg.kernel_broadcast_b > 0)
        {
            offset_b = tile_size_b * (tile_index_b % Cfg.kernel_broadcast_b);
        }
        run_t_step(base_address_a + offset_a, base_address_b + offset_b);
    }
    else if constexpr (S.strength_reduce_addrs)
    {
        std::uint32_t address_a    = base_address_a + tile_size_a * tile_index_a;
        std::uint32_t address_b    = base_address_b + tile_size_b * tile_index_b;
        const std::uint32_t step_a = S.reuse_a ? (tile_size_a * eff_kt) : 0u;
        const std::uint32_t step_b = S.reuse_a ? 0u : tile_size_b;

        for (std::uint32_t t = 0; t < S.t_dim;)
        {
            run_t_step(address_a, address_b);
            if (++t == S.t_dim)
            {
                break;
            }
            if constexpr (S.reuse_a)
            {
                address_a += step_a;
            }
            else
            {
                address_b += step_b;
            }
        }
    }
    else
    {
        for (std::uint32_t t = 0; t < S.t_dim; t++)
        {
            std::uint32_t idx_a = tile_index_a + (S.reuse_a ? (t * eff_kt) : 0u);
            std::uint32_t idx_b = tile_index_b + (S.reuse_a ? 0u : t);
            if constexpr (Cfg.kernel_broadcast_a > 0)
            {
                idx_a %= Cfg.kernel_broadcast_a;
            }
            if constexpr (Cfg.kernel_broadcast_b > 0)
            {
                idx_b %= Cfg.kernel_broadcast_b;
            }
            run_t_step(base_address_a + tile_size_a * idx_a, base_address_b + tile_size_b * idx_b);
        }
    }
}

/**
 * @brief Fused multi-K-step compile-time unpack execute for Blackhole block matmul.
 *
 * Hoists state_bank, reuse_a, t_dim, partial_face, TMP_LO multiply, and initial L1 base offset computation outside
 * the k_steps loop, advancing L1 addresses incrementally across k_steps with zero per-step 32-bit multiplies.
 * Equivalent to k_steps calls of _llk_unpack_AB_matmul_block_<Cfg> with tile_index_a + k * in0_k_stride and
 * tile_index_b + k * in1_k_stride.
 */
template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_block_k_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride,
    const std::uint32_t in0_k_stride            = 1,
    const std::uint32_t kt_dim                  = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape)
{
    if (k_steps == 0)
    {
        return;
    }

    constexpr ckernel::BhMatmulStrategy S = ckernel::select_bh_matmul_strategy<Cfg>();
    constexpr int PartialFaceA            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in1_shape) ? 1 : 0);
    constexpr int PartialFaceB            = Cfg.runtime_shapes ? -1 : (ckernel::matmul_unpack_face_by_face(Cfg.in0_shape) ? 1 : 0);

    const ckernel::TensorShape eff_in0 = Cfg.runtime_shapes ? in0_tensor_shape : Cfg.in0_shape;
    const ckernel::TensorShape eff_in1 = Cfg.runtime_shapes ? in1_tensor_shape : Cfg.in1_shape;

    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_k_", eff_in0);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_block_k_", eff_in1);

    namespace sync                 = hal::sync;
    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    const std::uint32_t eff_kt     = (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim;

    if constexpr (S.is_1x1)
    {
        [[maybe_unused]] const bool rt_partial_b = (PartialFaceB == -1) ? ckernel::matmul_unpack_face_by_face(eff_in0) : (PartialFaceB == 1);
        [[maybe_unused]] const bool rt_partial_a = (PartialFaceA == -1) ? ckernel::matmul_unpack_face_by_face(eff_in1) : (PartialFaceA == 1);

        auto run_1x1_step = [&](const std::uint32_t address_a, const std::uint32_t address_b) __attribute__((always_inline))
        {
            hal_lib::wait_for_next_context(2);
            _llk_unpack_configure_addresses_(address_b, address_a, bank);
            sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
            sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

            if constexpr (PartialFaceB == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else if constexpr (PartialFaceB == 0)
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
            else if (rt_partial_b)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }

            if constexpr (PartialFaceA == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else if constexpr (PartialFaceA == 0)
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
            else if (rt_partial_a)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }

            sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
            hal_lib::switch_config_context(unp_cfg_context);
        };

        if constexpr (Cfg.kernel_broadcast_a == 0 && Cfg.kernel_broadcast_b == 0)
        {
            std::uint32_t addr_a         = base_address_a + tile_size_a * tile_index_a;
            std::uint32_t addr_b         = base_address_b + tile_size_b * tile_index_b;
            const std::uint32_t k_step_a = tile_size_a * in0_k_stride;
            const std::uint32_t k_step_b = tile_size_b * in1_k_stride;
            for (std::uint32_t k = 0; k < k_steps;)
            {
                run_1x1_step(addr_a, addr_b);
                if (++k == k_steps)
                {
                    break;
                }
                addr_a += k_step_a;
                addr_b += k_step_b;
            }
        }
        else
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                std::uint32_t idx_a = tile_index_a + k * in0_k_stride;
                std::uint32_t idx_b = tile_index_b + k * in1_k_stride;
                if constexpr (Cfg.kernel_broadcast_a > 0)
                {
                    idx_a %= Cfg.kernel_broadcast_a;
                }
                if constexpr (Cfg.kernel_broadcast_b > 0)
                {
                    idx_b %= Cfg.kernel_broadcast_b;
                }
                run_1x1_step(base_address_a + tile_size_a * idx_a, base_address_b + tile_size_b * idx_b);
            }
        }
        return;
    }

    // Hoist TMP_LO multiply once across all k_steps when !reuse_a uses GPR stepping.
    if constexpr (!S.reuse_a && (S.cfgshiftmask_mode != ckernel::BhCfgShiftMaskMode::Enabled))
    {
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
    }

    [[maybe_unused]] const bool rt_partial_reused = S.reuse_a ? ((PartialFaceB == -1) ? ckernel::matmul_unpack_face_by_face(eff_in0) : (PartialFaceB == 1))
                                                              : ((PartialFaceA == -1) ? ckernel::matmul_unpack_face_by_face(eff_in1) : (PartialFaceA == 1));

    auto run_t_step = [&](const std::uint32_t address_a, const std::uint32_t address_b) __attribute__((always_inline))
    {
        hal_lib::wait_for_next_context(2);
        _llk_unpack_configure_addresses_(address_b, address_a, bank);
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if constexpr (S.reuse_a)
        {
            if constexpr (PartialFaceB == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else if constexpr (PartialFaceB == 0)
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
            else if (rt_partial_reused)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
        }
        else
        {
            if constexpr (PartialFaceA == 1)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else if constexpr (PartialFaceA == 0)
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
            else if (rt_partial_reused)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
        }

        if (unp_cfg_context == 0)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<S.rut_dim, 0, hal::mop::MaskHigh::Preset>();
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<S.rut_dim, S.ctx1_zmask, hal::mop::MaskHigh::Preset>();
        }

        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
        hal_lib::switch_config_context(unp_cfg_context);
    };

    if constexpr (Cfg.kernel_broadcast_a == 0 && Cfg.kernel_broadcast_b == 0)
    {
        std::uint32_t k_addr_a       = base_address_a + tile_size_a * tile_index_a;
        std::uint32_t k_addr_b       = base_address_b + tile_size_b * tile_index_b;
        const std::uint32_t k_step_a = tile_size_a * in0_k_stride;
        const std::uint32_t k_step_b = tile_size_b * in1_k_stride;

        if constexpr (S.t_dim == 1u)
        {
            for (std::uint32_t k = 0; k < k_steps;)
            {
                run_t_step(k_addr_a, k_addr_b);
                if (++k == k_steps)
                {
                    break;
                }
                k_addr_a += k_step_a;
                k_addr_b += k_step_b;
            }
        }
        else
        {
            const std::uint32_t t_step_a = S.reuse_a ? (tile_size_a * eff_kt) : 0u;
            const std::uint32_t t_step_b = S.reuse_a ? 0u : tile_size_b;
            for (std::uint32_t k = 0; k < k_steps;)
            {
                std::uint32_t address_a = k_addr_a;
                std::uint32_t address_b = k_addr_b;
                for (std::uint32_t t = 0; t < S.t_dim;)
                {
                    run_t_step(address_a, address_b);
                    if (++t == S.t_dim)
                    {
                        break;
                    }
                    if constexpr (S.reuse_a)
                    {
                        address_a += t_step_a;
                    }
                    else
                    {
                        address_b += t_step_b;
                    }
                }
                if (++k == k_steps)
                {
                    break;
                }
                k_addr_a += k_step_a;
                k_addr_b += k_step_b;
            }
        }
    }
    else
    {
        for (std::uint32_t k = 0; k < k_steps; k++)
        {
            const std::uint32_t base_idx_a = tile_index_a + k * in0_k_stride;
            const std::uint32_t base_idx_b = tile_index_b + k * in1_k_stride;
            for (std::uint32_t t = 0; t < S.t_dim; t++)
            {
                std::uint32_t idx_a = base_idx_a + (S.reuse_a ? (t * eff_kt) : 0u);
                std::uint32_t idx_b = base_idx_b + (S.reuse_a ? 0u : t);
                if constexpr (Cfg.kernel_broadcast_a > 0)
                {
                    idx_a %= Cfg.kernel_broadcast_a;
                }
                if constexpr (Cfg.kernel_broadcast_b > 0)
                {
                    idx_b %= Cfg.kernel_broadcast_b;
                }
                run_t_step(base_address_a + tile_size_a * idx_a, base_address_b + tile_size_b * idx_b);
            }
        }
    }
}

/**
 * @brief Dynamic-geometry fused multi-K-step unpack execute for Blackhole matmul_block_k.
 *
 * Hoists state_bank, reuse_a, t_dim, partial_face, TMP_LO multiply, and initial L1 base offsets outside the
 * k_steps loop and steps L1 pointers incrementally across k_steps and t_dim. Uses the 0xffff context-1 mask
 * when rut_dim > 8 (SyncFull 16-bit Dest).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
inline void _llk_unpack_AB_matmul_k_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride,
    const std::uint32_t in0_k_stride = 1)
{
    if (k_steps == 0)
    {
        return;
    }

    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_k_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_k_", in1_tensor_shape);

    namespace sync                 = hal::sync;
    const hal::cfg::StateBank bank = hal::cfg::state_bank();

    // Direct 1x1 fast k-loop (SyncHalf and SyncFull).
    if (__builtin_expect(ct_dim == 1u && rt_dim == 1u, 0))
    {
        const bool partial_b = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);
        const bool partial_a = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
        auto run_1x1         = [&](const std::uint32_t addr_a, const std::uint32_t addr_b) __attribute__((always_inline))
        {
            hal_lib::wait_for_next_context(2);
            _llk_unpack_configure_addresses_(addr_b, addr_a, bank);
            sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
            sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();
            if (partial_b)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
            if (partial_a)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
            sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
            hal_lib::switch_config_context(unp_cfg_context);
        };

        if constexpr (kernel_broadcast_a == 0 && kernel_broadcast_b == 0)
        {
            std::uint32_t addr_a         = base_address_a + tile_size_a * tile_index_a;
            std::uint32_t addr_b         = base_address_b + tile_size_b * tile_index_b;
            const std::uint32_t k_step_a = tile_size_a * in0_k_stride;
            const std::uint32_t k_step_b = tile_size_b * in1_k_stride;
            for (std::uint32_t k = 0; k < k_steps;)
            {
                run_1x1(addr_a, addr_b);
                if (++k == k_steps)
                {
                    break;
                }
                addr_a += k_step_a;
                addr_b += k_step_b;
            }
        }
        else
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                std::uint32_t idx_a = tile_index_a + k * in0_k_stride;
                std::uint32_t idx_b = tile_index_b + k * in1_k_stride;
                if constexpr (kernel_broadcast_a > 0)
                {
                    idx_a %= kernel_broadcast_a;
                }
                if constexpr (kernel_broadcast_b > 0)
                {
                    idx_b %= kernel_broadcast_b;
                }
                run_1x1(base_address_a + tile_size_a * idx_a, base_address_b + tile_size_b * idx_b);
            }
        }
        return;
    }

    const bool reuse_a           = ct_dim >= rt_dim;
    const std::uint32_t t_dim    = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim  = reuse_a ? ct_dim : rt_dim;
    const bool partial_face      = ckernel::matmul_unpack_face_by_face(reuse_a ? in0_tensor_shape : in1_tensor_shape);
    const std::uint32_t ctx1_msk = (rut_dim > 8u) ? 0xffffu : 0xffu;

    if (!reuse_a)
    {
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
    }

    auto run_t_step = [&](const std::uint32_t address_a, const std::uint32_t address_b) __attribute__((always_inline))
    {
        hal_lib::wait_for_next_context(2);
        _llk_unpack_configure_addresses_(address_b, address_a, bank);
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if (reuse_a)
        {
            if (partial_face)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
        }
        else
        {
            if (partial_face)
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
        }

        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(rut_dim, unp_cfg_context == 0 ? 0u : ctx1_msk);

        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
        hal_lib::switch_config_context(unp_cfg_context);
    };

    if constexpr (kernel_broadcast_a == 0 && kernel_broadcast_b == 0)
    {
        std::uint32_t k_addr_a       = base_address_a + tile_size_a * tile_index_a;
        std::uint32_t k_addr_b       = base_address_b + tile_size_b * tile_index_b;
        const std::uint32_t k_step_a = tile_size_a * in0_k_stride;
        const std::uint32_t k_step_b = tile_size_b * in1_k_stride;
        const std::uint32_t t_step_a = reuse_a ? (tile_size_a * kt_dim) : 0u;
        const std::uint32_t t_step_b = reuse_a ? 0u : tile_size_b;

        for (std::uint32_t k = 0; k < k_steps;)
        {
            std::uint32_t address_a = k_addr_a;
            std::uint32_t address_b = k_addr_b;
            for (std::uint32_t t = 0; t < t_dim;)
            {
                run_t_step(address_a, address_b);
                if (++t == t_dim)
                {
                    break;
                }
                address_a += t_step_a;
                address_b += t_step_b;
            }
            if (++k == k_steps)
            {
                break;
            }
            k_addr_a += k_step_a;
            k_addr_b += k_step_b;
        }
    }
    else
    {
        for (std::uint32_t k = 0; k < k_steps; k++)
        {
            const std::uint32_t base_idx_a = tile_index_a + k * in0_k_stride;
            const std::uint32_t base_idx_b = tile_index_b + k * in1_k_stride;
            for (std::uint32_t t = 0; t < t_dim; t++)
            {
                std::uint32_t idx_a = base_idx_a + (reuse_a ? (t * kt_dim) : 0u);
                std::uint32_t idx_b = base_idx_b + (reuse_a ? 0u : t);
                if constexpr (kernel_broadcast_a > 0)
                {
                    idx_a %= kernel_broadcast_a;
                }
                if constexpr (kernel_broadcast_b > 0)
                {
                    idx_b %= kernel_broadcast_b;
                }
                run_t_step(base_address_a + tile_size_a * idx_a, base_address_b + tile_size_b * idx_b);
            }
        }
    }
}

/**
 * @brief Lightweight post-intervening-op unpack re-arm for steady-state loops (e.g. SDPA mm_no_mop_reinit_short).
 *
 * Combines Unpacker0 and Unpacker1 SETADC writes into a single dual-client counter setup when both operand tile
 * shapes match (the common full-32x32 case) and eliminates partial-face branching when @p FullFaceOnly is true.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf, bool FullFaceOnly = false>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_reinit_(
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1,
    const std::uint32_t kt_dim                  = 1,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_reinit_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_reinit_", in1_tensor_shape);

    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(transpose);

    if constexpr (FullFaceOnly)
    {
        // Both operands are full 32x32 tiles: program X/Z/W for both unpackers in one dual-client call.
        constexpr std::uint32_t full_x_end = TILE_R_DIM * TILE_C_DIM - 1u;
        adc::set<adc::AddrCounter {.channel0 = {.x = 0, .z = 0, .w = 0}, .channel1 = {.x = full_x_end, .z = 0, .w = 0}}
                     .for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
        _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(
            ct_dim, rt_dim, kt_dim, true /*set_kt_dim*/, false /*unpA_partial_face*/, false /*unpB_partial_face*/);
        return;
    }

    const std::uint32_t unpA_face_r_dim = in1_tensor_shape.face_r_dim;
    const std::uint32_t unpB_face_r_dim = in0_tensor_shape.face_r_dim;
    const std::uint32_t unpA_num_faces  = in1_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces  = in0_tensor_shape.total_num_faces();
    const bool unpA_partial_face        = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face        = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    if (__builtin_expect(!unpA_partial_face && !unpB_partial_face, 1))
    {
        const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1u;
        const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1u;
        if (__builtin_expect(unpA_x_end == unpB_x_end, 1))
        {
            adc::set(adc::AddrCounter {.channel0 = {.x = 0, .z = 0, .w = 0}, .channel1 = {.x = unpA_x_end, .z = 0, .w = 0}}
                         .for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>());
        }
        else
        {
            adc::set<
                adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
        }
        _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(ct_dim, rt_dim, kt_dim, true /*set_kt_dim*/, false, false);
    }
    else
    {
        adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
        if (unpA_partial_face)
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
        }
        else
        {
            const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1u;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
        }
        if (unpB_partial_face)
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
        }
        else
        {
            const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1u;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
        }
        _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(
            ct_dim, rt_dim, kt_dim, true /*set_kt_dim*/, unpA_partial_face, unpB_partial_face);
    }
}

/**
 * @brief Ultra-fast matmul-to-matmul dimension re-arm when no intervening op clobbered Haloize_mode/SETADC/MOP.
 *
 * When @p reuse_or_cfgshiftmask_changed is false, skips Haloize_mode, SETADC, replay recording, and MOP
 * programming completely, updating only @c KT_DIM (and @c Scratch::val on SyncFull !reuse_a CFGSHIFTMASK).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_reinit_dims_(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const bool reuse_or_cfgshiftmask_changed    = false,
    const bool use_cfgshiftmask_on_syncfull     = false,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    if (reuse_or_cfgshiftmask_changed)
    {
        const bool unpA_partial_face = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
        const bool unpB_partial_face = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);
        _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(
            ct_dim, rt_dim, kt_dim, true /*set_kt_dim*/, unpA_partial_face, unpB_partial_face);
        return;
    }

    const bool reuse_a = ct_dim >= rt_dim;
    if (!reuse_a)
    {
        hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), kt_dim);
        if constexpr (Dst == DstSync::SyncFull)
        {
            if (use_cfgshiftmask_on_syncfull)
            {
                hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
                hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
                hal::cfg::write<
                    hal::cfg::Access::TensixCfgUnit,
                    hal::cfg::Scratch::val,
                    hal::cfg::Sec::S0,
                    hal::cfg::GprTransferSize::Bits32,
                    hal::cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TMP_LO>());
            }
        }
    }
}
