// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h" // constants and types only (p_gpr_unpack, ...)
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_matmul_config.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_unpack.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{

// One whole-tile (or one half-face of a partial-face tile) UNPACR of a matmul operand, configuration context 0 with the
// thread override.
constexpr hal::unpack::Transfer matmul_unpack(const std::uint8_t z_increment, const hal::unpack::SrcHandoff handoff)
{
    return {
        .increments = {.channel0 = {.z = z_increment}, .channel1 = {.z = z_increment}},
        .handoff    = handoff,
    };
}

template <hal::unpack::Engine E>
struct MatmulUnpackOps
{
    // Whole tile
    static constexpr hal::Operation tile =
        hal::unpack::Unpacker {E}.operation().transfer<matmul_unpack(0 /*z_increment*/, hal::unpack::SrcHandoff::FlipAndSetDataValid)>();
    // Partial face, first half
    static constexpr hal::Operation face_keep =
        hal::unpack::Unpacker {E}.operation().transfer<matmul_unpack(1 /*z_increment*/, hal::unpack::SrcHandoff::Keep)>();
    // Partial face, second half
    static constexpr hal::Operation face_valid =
        hal::unpack::Unpacker {E}.operation().transfer<matmul_unpack(1 /*z_increment*/, hal::unpack::SrcHandoff::FlipAndSetDataValid)>();
};

using MatmulUnpackA = MatmulUnpackOps<hal::unpack::Engine::Unpacker0>; // SrcA
using MatmulUnpackB = MatmulUnpackOps<hal::unpack::Engine::Unpacker1>; // SrcB

// Channel-0 and channel-1 Z of one unpacker back to 0.
template <adc::Client C>
inline constexpr adc::AddrCounter matmul_z_reset = adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}.for_clients<C>();

// One partial-face unpack: zero the bank, unpack two half faces (data valid on the second), rewind Z.
template <hal::unpack::Engine E, adc::Client C>
inline __attribute__((always_inline)) void matmul_unpack_partial_face()
{
    hal::unpack::Unpacker {E}.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
    hal::run(MatmulUnpackOps<E>::face_keep);
    hal::run(MatmulUnpackOps<E>::face_valid);
    adc::set<matmul_z_reset<C>>();
}

// One replay-buffer step of the streamed operand: unpack, then (unless kernel broadcast pins the tile) advance the base
// address of configuration context Cntx by the tile size held in Scratch::val (CFGSHIFTMASK) or GPR TileSizeGpr.
template <
    hal::unpack::Engine E,
    adc::Client C,
    std::uint32_t Unpacker,
    std::uint32_t Cntx,
    std::uint32_t TileSizeGpr,
    bool KernelBroadcast,
    bool UseCfgShiftMask>
inline __attribute__((always_inline)) void matmul_unpack_and_advance(const bool partial_face)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    if (partial_face)
    {
        matmul_unpack_partial_face<E, C>();
    }
    else
    {
        hal::run(MatmulUnpackOps<E>::tile);
    }
    if constexpr (!KernelBroadcast)
    {
        if constexpr (UseCfgShiftMask)
        {
            cfg::add_scratch<cfg::Unpacker[Unpacker].Cntx[Cntx].Base, cfg::Sec::S0, cfg::ScratchSec::Thread, cfg::WrcfgCompletion::Wait>();
        }
        else
        {
            cfg::read<cfg::Access::TensixCfgUnit, cfg::Unpacker[Unpacker].Cntx[Cntx].Base, cfg::Sec::S0>(hal::gpr<p_gpr_unpack::TMP0>());
            hal::scalar::add(hal::gpr<p_gpr_unpack::TMP0>(), hal::gpr<TileSizeGpr>(), hal::gpr<p_gpr_unpack::TMP0>());
            sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
            cfg::write<
                cfg::Access::TensixCfgUnit,
                cfg::Unpacker[Unpacker].Cntx[Cntx].Base,
                cfg::Sec::S0,
                cfg::GprTransferSize::Bits32,
                cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TMP0>());
            // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
            hal::nop::thread();
        }
    }
}

// CFGSHIFTMASK shrinks the streamed-operand address step from 5 Tensix ops (RDCFG+ADDDMAREG+STALLWAIT+WRCFG+NOP) to 2
// (CFGSHIFTMASK+NOP). On DstSync::SyncHalf, for <=1-byte formats (Bfp8/4/2, Int8/UInt8, Fp8: low 2 bits >= 2) and
// partial-face tiles, UNPACR finishes in <10 cycles so CFGSHIFTMASK yields a 24-32% unpack speedup, while 16b/32b
// formats keep the GPR add hidden behind UNPACR and avoid L1/Dest contention with concurrent PACR writes. On
// DstSync::SyncFull there is no concurrent Packer contention, so reuse_a enables <=2-byte formats (including
// Float16/Float16_b) and !reuse_a enables <=1-byte formats.
template <DstSync Dst, bool ReuseA>
inline bool matmul_stream_uses_cfgshiftmask(const bool partial_face)
{
    namespace cfg = hal::cfg;
    if (partial_face)
    {
        return true;
    }
    constexpr cfg::Sec sec     = ReuseA ? cfg::Sec::S0 : cfg::Sec::S1;
    const std::uint32_t in_fmt = cfg::read<cfg::Access::MMIO, cfg::Thcon[cfg::Reg0].TileDescriptor.InDataFormat, sec>();
    if constexpr (Dst == DstSync::SyncFull && ReuseA)
    {
        return (in_fmt & 0x3u) >= 1u;
    }
    else
    {
        return (in_fmt & 0x3u) >= 2u;
    }
}

} // namespace hal_lib

/**
 * @brief Set the SrcA address step used to stream matmul in1 columns.
 *
 * tile_size is in unpacker L1 address units (16-byte words), not bytes. Only the
 * column-streaming path (ct_dim >= rt_dim, no in1 kernel broadcast) uses this step.
 * A stride of one restores the normal contiguous-tile step.
 */
inline void _llk_unpack_AB_matmul_set_in1_column_stride_(const std::uint32_t tile_size, const std::uint32_t stride_tiles)
{
    LLK_ASSERT(tile_size > 0 && tile_size <= 0xffff, "Matmul tile size must fit the SrcA address-step register");
    LLK_ASSERT(stride_tiles > 0 && stride_tiles <= 0xffff / tile_size, "Matmul column stride must fit the SrcA address-step register");
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_A>(), LOWER_HALFWORD(tile_size * stride_tiles));
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
    hal::cfg::
        write<hal::cfg::Access::TensixCfgUnit, hal::cfg::Scratch::val, hal::cfg::Sec::S0, hal::cfg::GprTransferSize::Bits32, hal::cfg::WrcfgCompletion::Wait>(
            hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
}

/**
 * @brief Program the unpacker MOP/replay buffer for a matmul operand unpack.
 *
 * Builds a replay buffer that unpacks the streamed (non-reused) operand and advances its L1 base
 * address by one tile each step. Which operand is reused versus streamed is chosen by comparing
 * ct_dim and rt_dim (reuse_a = ct_dim >= rt_dim); operand A maps to SrcB and operand B to SrcA.
 * The address bump is suppressed under kernel broadcast.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB).
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
inline void _llk_unpack_AB_matmul_mop_config_impl_(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const bool set_kt_dim,
    const bool unpA_partial_face,
    const bool unpB_partial_face)
{
    const bool reuse_a = ct_dim >= rt_dim;
    // Emit MOP programming inside each branch so replay_buf_run_len stays a compile-time constant when partial_face is
    // constant, avoiding runtime TT_OP_REPLAY bit-packing in REINIT.
    const auto program_mop = [](const std::uint32_t run_len) __attribute__((always_inline))
    {
        // Template 0, A0 only (no B, no A1-A3): the context-0 half of the replay buffer when the mask bit is clear, the
        // context-1 half when it is set. Production also stores 0 into the unused B, A1-A3 and SkipB slots; the HAL
        // stores only the slots the flags enable.
        hal::mop::program(hal::mop::foreach_mask_bit(
            hal::mop::if_clear(hal::replay::get_operation(hal::replay::BufferRange {0 /*start*/, run_len})),          // runs when context is 0
            hal::mop::otherwise(hal::replay::get_operation(hal::replay::BufferRange {run_len /*start*/, run_len})))); // runs when context is 1
    };

    if (__builtin_expect(reuse_a, 1))
    {
        static_assert(kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
        // Stream in1 (SrcA): one step per configuration context, each advancing that context's base address.
        constexpr std::uint32_t min_ct_cfgshiftmask = (Dst == DstSync::SyncFull) ? 2 : 3;
        const bool use_cfgshiftmask =
            (kernel_broadcast_b != 1) && (ct_dim >= min_ct_cfgshiftmask) && hal_lib::matmul_stream_uses_cfgshiftmask<Dst, true>(unpA_partial_face);
        if (!use_cfgshiftmask)
        {
            const std::uint32_t replay_buf_prog_len = (kernel_broadcast_b == 1) ? (unpA_partial_face ? 8 : 2) : (unpA_partial_face ? 18 : 12);
            const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;
            hal::replay::record(
                hal::replay::BufferRange {0 /*start*/, replay_buf_prog_len},
                [unpA_partial_face]
                {
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        0 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1,
                        false /*UseCfgShiftMask*/>(unpA_partial_face);
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        1 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1,
                        false /*UseCfgShiftMask*/>(unpA_partial_face);
                });
            program_mop(replay_buf_run_len);
        }
        else
        {
            const std::uint32_t replay_buf_prog_len = unpA_partial_face ? 12 : 6;
            const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;
            hal::replay::record(
                hal::replay::BufferRange {0 /*start*/, replay_buf_prog_len},
                [unpA_partial_face]
                {
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        0 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1,
                        true /*UseCfgShiftMask*/>(unpA_partial_face);
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        1 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1,
                        true /*UseCfgShiftMask*/>(unpA_partial_face);
                });
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
            hal::cfg::write<
                hal::cfg::Access::TensixCfgUnit,
                hal::cfg::Scratch::val,
                hal::cfg::Sec::S0,
                hal::cfg::GprTransferSize::Bits32,
                hal::cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
            program_mop(replay_buf_run_len);
        }
    }
    else
    {
        static_assert(kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
        if (set_kt_dim)
        {
            // KT_DIM is only read on !reuse_a; skip the SETDMAREG completely on reuse_a.
            hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), LOWER_HALFWORD(kt_dim));
        }
        bool use_cfgshiftmask = false;
        if constexpr (Dst == DstSync::SyncFull)
        {
            use_cfgshiftmask = (kernel_broadcast_a != 1) && set_kt_dim && hal_lib::matmul_stream_uses_cfgshiftmask<Dst, false>(unpB_partial_face);
        }
        if (!use_cfgshiftmask)
        {
            // Stream in0 (SrcB), stepping by the kt_dim-scaled tile size in TMP_LO.
            const std::uint32_t replay_buf_prog_len = (kernel_broadcast_a == 1) ? (unpB_partial_face ? 8 : 2) : (unpB_partial_face ? 18 : 12);
            const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;
            hal::replay::record(
                hal::replay::BufferRange {0 /*start*/, replay_buf_prog_len},
                [unpB_partial_face]
                {
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker1,
                        hal_lib::adc::Client::Unpacker1,
                        1 /*Unpacker*/,
                        0 /*Cntx*/,
                        p_gpr_unpack::TMP_LO,
                        kernel_broadcast_a == 1,
                        false /*UseCfgShiftMask*/>(unpB_partial_face);
                    hal_lib::matmul_unpack_and_advance<
                        hal::unpack::Engine::Unpacker1,
                        hal_lib::adc::Client::Unpacker1,
                        1 /*Unpacker*/,
                        1 /*Cntx*/,
                        p_gpr_unpack::TMP_LO,
                        kernel_broadcast_a == 1,
                        false /*UseCfgShiftMask*/>(unpB_partial_face);
                });
            program_mop(replay_buf_run_len);
        }
        else
        {
            if constexpr (Dst == DstSync::SyncFull)
            {
                const std::uint32_t replay_buf_prog_len = unpB_partial_face ? 12 : 6;
                const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;
                hal::replay::record(
                    hal::replay::BufferRange {0 /*start*/, replay_buf_prog_len},
                    [unpB_partial_face]
                    {
                        hal_lib::matmul_unpack_and_advance<
                            hal::unpack::Engine::Unpacker1,
                            hal_lib::adc::Client::Unpacker1,
                            1 /*Unpacker*/,
                            0 /*Cntx*/,
                            p_gpr_unpack::TMP_LO,
                            kernel_broadcast_a == 1,
                            true /*UseCfgShiftMask*/>(unpB_partial_face);
                        hal_lib::matmul_unpack_and_advance<
                            hal::unpack::Engine::Unpacker1,
                            hal_lib::adc::Client::Unpacker1,
                            1 /*Unpacker*/,
                            1 /*Cntx*/,
                            p_gpr_unpack::TMP_LO,
                            kernel_broadcast_a == 1,
                            true /*UseCfgShiftMask*/>(unpB_partial_face);
                    });
                hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
                hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
                hal::cfg::write<
                    hal::cfg::Access::TensixCfgUnit,
                    hal::cfg::Scratch::val,
                    hal::cfg::Sec::S0,
                    hal::cfg::GprTransferSize::Bits32,
                    hal::cfg::WrcfgCompletion::Deferred>(hal::gpr<p_gpr_unpack::TMP_LO>());
                program_mop(replay_buf_run_len);
            }
        }
    }
}

template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
inline void _llk_unpack_AB_matmul_mop_config_(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const ckernel::TensorShape in0_tensor_shape, const ckernel::TensorShape in1_tensor_shape)
{
    // in0/inA - loaded to SrcB
    // in1/inB - loaded to SrcA
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in1_tensor_shape);
    const bool unpA_partial_face = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);
    _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(
        ct_dim, rt_dim, 0 /*kt_dim*/, false /*set_kt_dim*/, unpA_partial_face, unpB_partial_face);
}

/**
 * @brief Initialize the unpacker for a matmul (A x B) operation.
 *
 * Re-enables within-face transpose if needed, programs per-unpacker datum counts (full-tile or
 * face-by-face for partial faces), stashes kt_dim into a GPR for tile-size scaling, and programs
 * the matmul MOP.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @param transpose: Nonzero to enable within-face (16x16) transpose for SrcA.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB). A tile shorter than 32 rows is unpacked face by face.
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA). A tile shorter than 32 rows is unpacked face by face.
 * @note Call @ref _llk_unpack_AB_matmul_uninit_ to restore the modified datum-count state.
 * @ref _llk_unpack_AB_matmul_ is the matching execute call.
 * @ref _llk_math_matmul_init_ is the matching init on the math thread (consumes SrcA/SrcB).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_init_(
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1,
    const std::uint32_t kt_dim                  = 1,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_init_", in1_tensor_shape);
    // Unpacker A feeds SrcA from in1; unpacker B feeds SrcB from in0.
    const std::uint32_t unpA_face_r_dim = in1_tensor_shape.face_r_dim;
    const std::uint32_t unpB_face_r_dim = in0_tensor_shape.face_r_dim;
    const std::uint32_t unpA_num_faces  = in1_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces  = in0_tensor_shape.total_num_faces();
    const bool unpA_partial_face        = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face        = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");
    // 16x16 matmul not supported - no dedicated math path; falls to 32x32 default which is incorrect for < 4 faces
    LLK_ASSERT(!(unpA_num_faces == 1 && unpB_num_faces == 1), "16x16 by 16x16 matmul is not supported");

    // also turn on within_face_16x16_transpose if it was turned off by datacopy at runtime
    // on WH, the unpacker performs both transpose of faces as well as transpose each face.
    // the former is configured in mop, the latter is configured in cfg register in hw_configure
    // in large matmul, datacopy will disable the transpose of faces, so we need it turn it back on for matmul.
    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(transpose);

    // Z and W of both channels of both unpackers
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    if (unpA_partial_face)
    {
        // Do face by face unpacking. Need to program correct face dim
        // to compute address of the next face
        hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
    }
    else
    {
        const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
        // X start on channel 0, X end on channel 1
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
    }

    if (unpB_partial_face)
    {
        // Do face by face unpacking. Need to program correct face dim
        // to compute address of the next face
        hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
    }
    else
    {
        // Do full tile unpacking. No need to program face dim
        // as address counter pointing to the face is not incremented
        const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());
    }

    _llk_unpack_AB_matmul_mop_config_impl_<kernel_broadcast_a, kernel_broadcast_b, Dst>(
        ct_dim, rt_dim, kt_dim, true /*set_kt_dim*/, unpA_partial_face, unpB_partial_face);
}

/**
 * @brief No-op after a matmul operation.
 *
 * x-start/x-end is transient and reprogrammed by the next operation's init (see tt-llk#1036), so
 * there is nothing to restore here.
 *
 * @note Call @ref _llk_unpack_AB_matmul_init_ before this function.
 */
inline void _llk_unpack_AB_matmul_uninit_()
{
}

/**
 * @brief Unpack the operand tiles for a matmul (A x B) into SrcA and SrcB.
 *
 * Iterates over the reused dimension, computing per-tile L1 addresses (with optional kernel-
 * broadcast wraparound and kt_dim striding), and unpacks operand A to SrcB / operand B to SrcA
 * for each step while synchronizing through the unpack semaphore and config-context switching.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @param base_address_a: L1 base address of operand A's tile buffer.
 * @param base_address_b: L1 base address of operand B's tile buffer.
 * @param tile_index_a: Starting tile index into operand A.
 * @param tile_index_b: Starting tile index into operand B.
 * @param tile_size_a: Size of one operand A tile, used to compute per-tile offsets.
 * @param tile_size_b: Size of one operand B tile, used to compute per-tile offsets.
 * @param in0_tensor_shape: Tile shape of in0 (operand A, loaded to SrcB); must match the init call.
 * @param in1_tensor_shape: Tile shape of in1 (operand B, loaded to SrcA); must match the init call.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @note Call @ref _llk_unpack_AB_matmul_init_ with matching template args before this function, and
 *       @ref _llk_unpack_AB_matmul_uninit_ after it to restore modified state.
 * @ref _llk_math_matmul_ on the math thread consumes the SrcA/SrcB tiles unpacked here.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, DstSync Dst = DstSync::SyncHalf>
inline void _llk_unpack_AB_matmul_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    std::uint32_t ct_dim                        = 1,
    const std::uint32_t rt_dim                  = 1,
    const std::uint32_t kt_dim                  = 1)
{
    // In0/InA -> srcB (supports partial face)
    // In1/InB -> srcA
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_", in1_tensor_shape);

    namespace sync = hal::sync;

    const hal::cfg::StateBank bank = hal::cfg::state_bank();

    // Direct 1x1 unpack under SyncFull: bypasses MOP launch and the t-loop completely with zero codegen impact on
    // SyncHalf (where DestSync.Half k==1 timing and inlining budgets are sensitive).
    if constexpr (Dst == DstSync::SyncFull)
    {
        if (__builtin_expect(ct_dim == 1 && rt_dim == 1, 0))
        {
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

            // Wait for free context
            hal_lib::wait_for_next_context(2);

            // Validate and configure addresses (note: address_b goes to SEC0, address_a to SEC1 for matmul)
            _llk_unpack_configure_addresses_(address_b, address_a, bank);

            sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>(); // Trisc::SEMPOST for context acquire

            // Stall unpacker until pending CFG writes from Trisc have completed
            sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

            if (ckernel::matmul_unpack_face_by_face(in0_tensor_shape))
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker1, hal_lib::adc::Client::Unpacker1>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackB::tile);
            }
            if (ckernel::matmul_unpack_face_by_face(in1_tensor_shape))
            {
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }

            // T6::SEMGET for context release
            sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

            // Switch unpacker config context
            hal_lib::switch_config_context(unp_cfg_context);
            return;
        }
    }

    const bool reuse_a        = ct_dim >= rt_dim;
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;
    // Only one operand is unpacked here (in0 when reusing A, else in1). One flag instead of two keeps the TRISC
    // loop free of extra live registers.
    const bool partial_face = ckernel::matmul_unpack_face_by_face(reuse_a ? in0_tensor_shape : in1_tensor_shape);

    if (!reuse_a)
    {
        // In0 step = tile size * kt_dim
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
    }

    // Under SyncFull without kernel broadcast, strength-reduce per-t L1 address calculation so the inner t-loop
    // executes no 32-bit multiplies and GCC can strength-reduce tile_index_a/tile_index_b across the caller's k-loop.
    constexpr bool strength_reduce_addrs = (Dst == DstSync::SyncFull) && (kernel_broadcast_a == 0) && (kernel_broadcast_b == 0);

    auto run_t_step = [&](const std::uint32_t address_a, const std::uint32_t address_b) __attribute__((always_inline))
    {
        // Wait for free context
        hal_lib::wait_for_next_context(2);

        // Validate and configure addresses (note: address_b goes to SEC0, address_a to SEC1 for matmul)
        _llk_unpack_configure_addresses_(address_b, address_a, bank);

        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>(); // Trisc::SEMPOST for context acquire

        // Stall unpacker until pending CFG writes from Trisc have completed
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if (reuse_a)
        {
            if (partial_face)
            {
                // Do face by face unpacking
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
                // Do face by face unpacking
                hal_lib::matmul_unpack_partial_face<hal::unpack::Engine::Unpacker0, hal_lib::adc::Client::Unpacker0>();
            }
            else
            {
                hal::run(hal_lib::MatmulUnpackA::tile);
            }
        }

        // Run the MOP.
        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>((reuse_a ? ct_dim : rt_dim), unp_cfg_context == 0 ? 0 : 0xff);

        // T6::SEMGET for context release
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Switch unpacker config context
        hal_lib::switch_config_context(unp_cfg_context);
    };

    if constexpr (strength_reduce_addrs)
    {
        std::uint32_t address_a    = base_address_a + tile_size_a * tile_index_a;
        std::uint32_t address_b    = base_address_b + tile_size_b * tile_index_b;
        const std::uint32_t step_a = reuse_a ? (tile_size_a * kt_dim) : 0;
        const std::uint32_t step_b = reuse_a ? 0 : tile_size_b;

        for (std::uint32_t t = 0; t < t_dim;)
        {
            run_t_step(address_a, address_b);
            if (++t == t_dim)
            {
                break;
            }
            address_a += step_a;
            address_b += step_b;
        }
    }
    else
    {
        for (std::uint32_t t = 0; t < t_dim; t++)
        {
            std::uint32_t offset_address_a = tile_size_a * (tile_index_a + (reuse_a ? (t * kt_dim) : (0)));
            std::uint32_t offset_address_b = tile_size_b * (tile_index_b + (reuse_a ? (0) : (t)));
            if constexpr (kernel_broadcast_a > 0)
            {
                offset_address_a = tile_size_a * ((tile_index_a + (reuse_a ? ((t * kt_dim)) : (0))) % kernel_broadcast_a);
            }
            if constexpr (kernel_broadcast_b > 0)
            {
                offset_address_b = tile_size_b * ((tile_index_b + (reuse_a ? (0) : (t))) % kernel_broadcast_b);
            }
            run_t_step(base_address_a + offset_address_a, base_address_b + offset_address_b);
        }
    }
}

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
