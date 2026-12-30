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

// SyncHalf: one replay-buffer step of the streamed operand: unpack, then (unless kernel broadcast pins the tile) advance the base
// address of configuration context Cntx by the tile size held in GPR TileSizeGpr.
template <hal::unpack::Engine E, adc::Client C, std::uint32_t Unpacker, std::uint32_t Cntx, std::uint32_t TileSizeGpr, bool KernelBroadcast>
inline __attribute__((always_inline)) void matmul_unpack_and_advance_synchalf(const bool partial_face)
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
    if constexpr (KernelBroadcast)
    {
        hal::nop::thread();
        hal::nop::thread();
        hal::nop::thread();
        hal::nop::thread();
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
    }
    // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
    hal::nop::thread();
}

// SyncFull: one replay-buffer step of the streamed operand: unpack, then (unless kernel broadcast pins the tile) advance the base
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
// (CFGSHIFTMASK+NOP). A faster unpack is not always a faster matmul: some shapes take 1-2% longer from unpack to
// pack with it. The choice follows that measured end-to-end time. Both sequences step the address correctly for every
// format.
// - SyncHalf: never. It keeps the GPR step, because the faster step slows some k = 1 blocks.
// - SyncFull streaming in0 (SrcB): formats of at most 1 byte (Bfp8/4/2, Int8/UInt8, Fp8) and partial-face tiles; full-height tiles only with kt_dim > 1.
// - SyncFull streaming in1 (SrcA): see matmul_stream_in1_syncfull_uses_cfgshiftmask.
// src_format is the streamed operand's L1 format, passed by the caller. Its low two bits give the width: 0 is 32b, 1 is
// 16b, 2 and 3 are <=1 byte. Written without branches so a run-time format is checked in line with the init: a jump to an
// out-of-line check costs ~30 cycles.
__attribute__((always_inline)) inline bool matmul_stream_uses_cfgshiftmask(const bool partial_face, const std::uint32_t src_format)
{
    return partial_face | ((src_format & 0x2u) != 0);
}

// SyncFull, streaming in1 (SrcA) while in0 is reused. in0_rows is the in0 tile height; short in0 tiles measured
// differently from full-height ones, so they have their own limits.
__attribute__((always_inline)) inline bool matmul_stream_in1_syncfull_uses_cfgshiftmask(
    const bool partial_face, const std::uint32_t src_format, const std::uint32_t in0_rows, const std::uint32_t ct_dim)
{
    // Widths where the GPR step is faster for <=1-byte formats and full-height in0.
    constexpr std::uint32_t gpr_step_ct_dims = (1u << 2) | (1u << 4) | (1u << 8);

    const bool is_1_byte   = (src_format & 0x2u) != 0;
    const bool is_2_byte   = (src_format & 0x3u) == 1;
    const bool full_in0    = in0_rows >= TILE_R_DIM;
    const bool fast_full   = ((gpr_step_ct_dims >> (ct_dim & 31u)) & 1u) == 0;
    const bool fast_short  = (in0_rows >= 8) | (ct_dim >= 8);
    const bool fast_1_byte = (full_in0 & fast_full) | (!full_in0 & fast_short);
    const bool fast_2_byte = in0_rows >= 16;
    return partial_face | (is_1_byte & fast_1_byte) | (is_2_byte & fast_2_byte);
}

// True while the last matmul init streams in1 (SrcA) with CFGSHIFTMASK, so Scratch::val holds the SrcA step. Without
// reuse_a, Scratch::val may hold the SrcB step instead.
inline bool matmul_scratch_holds_srca_step = false;

} // namespace hal_lib

/**
 * @brief Set the SrcA address step used to stream matmul in1 columns.
 *
 * tile_size is in unpacker L1 address units (16-byte words), not bytes. Only the
 * column-streaming path (ct_dim >= rt_dim, no in1 kernel broadcast) uses this step.
 * A stride of one restores the normal contiguous-tile step.
 * Call after @ref _llk_unpack_AB_matmul_init_, which selects where the step is read from.
 */
template <DstSync Dst = DstSync::SyncHalf>
inline void _llk_unpack_AB_matmul_set_in1_column_stride_(const std::uint32_t tile_size, const std::uint32_t stride_tiles)
{
    LLK_ASSERT(tile_size > 0 && tile_size <= 0xffff, "Matmul tile size must fit the SrcA address-step register");
    LLK_ASSERT(stride_tiles > 0 && stride_tiles <= 0xffff / tile_size, "Matmul column stride must fit the SrcA address-step register");
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_A>(), LOWER_HALFWORD(tile_size * stride_tiles));
    if constexpr (Dst == DstSync::SyncFull)
    {
        if (hal_lib::matmul_scratch_holds_srca_step)
        {
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
            hal::cfg::write<
                hal::cfg::Access::TensixCfgUnit,
                hal::cfg::Scratch::val,
                hal::cfg::Sec::S0,
                hal::cfg::GprTransferSize::Bits32,
                hal::cfg::WrcfgCompletion::Wait>(hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
        }
    }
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
 * @tparam Dst: Destination synchronization mode (DstSync::SyncHalf or DstSync::SyncFull); gates CFGSHIFTMASK eligibility.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @param set_kt_dim: True to load kt_dim into p_gpr_unpack::KT_DIM (init path).
 * @param unpA_partial_face: True when in1 (loaded to SrcA) is unpacked face by face.
 * @param unpB_partial_face: True when in0 (loaded to SrcB) is unpacked face by face.
 * @param in0_src_format: L1 data format of in0; selects the address-step sequence.
 * @param in1_src_format: L1 data format of in1; selects the address-step sequence.
 * @param in0_rows: Height of an in0 tile in rows; selects the address-step sequence.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
inline void _llk_unpack_AB_matmul_mop_config_syncfull_(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const bool set_kt_dim,
    const bool unpA_partial_face,
    const bool unpB_partial_face,
    const std::uint32_t in0_src_format,
    const std::uint32_t in1_src_format,
    const std::uint32_t in0_rows)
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
        const bool use_cfgshiftmask = (kernel_broadcast_b != 1) & (ct_dim >= 2) &
                                      hal_lib::matmul_stream_in1_syncfull_uses_cfgshiftmask(unpA_partial_face, in1_src_format, in0_rows, ct_dim);
        hal_lib::matmul_scratch_holds_srca_step = use_cfgshiftmask;
        // Keep the GPR step in line: it serves every ct_dim below the minimum and the wider formats.
        if (__builtin_expect(!use_cfgshiftmask, 1))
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
        hal_lib::matmul_scratch_holds_srca_step = false;
        if (set_kt_dim)
        {
            // KT_DIM is only read on !reuse_a; skip the SETDMAREG completely on reuse_a.
            hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), LOWER_HALFWORD(kt_dim));
        }
        const bool use_cfgshiftmask = (kernel_broadcast_a != 1) && set_kt_dim && (unpB_partial_face | (kt_dim != 1)) &&
                                      hal_lib::matmul_stream_uses_cfgshiftmask(unpB_partial_face, in0_src_format);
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
    if constexpr (Dst == DstSync::SyncFull)
    {
        _llk_unpack_AB_matmul_mop_config_syncfull_<kernel_broadcast_a, kernel_broadcast_b>(
            ct_dim,
            rt_dim,
            0 /*kt_dim*/,
            false /*set_kt_dim*/,
            unpA_partial_face,
            unpB_partial_face,
            to_underlying(DataFormat::Float32),
            to_underlying(DataFormat::Float32),
            in0_tensor_shape.total_row_dim());
    }
    else
    {
        const bool reuse_a                      = ct_dim >= rt_dim;
        const std::uint32_t replay_buf_prog_len = (reuse_a && unpA_partial_face) ? 18 : ((!reuse_a && unpB_partial_face) ? 18 : 12);
        const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;

        const hal::replay::BufferRange replay_range {0 /*start*/, replay_buf_prog_len};
        if (reuse_a)
        {
            static_assert(kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
            // Stream in1 (SrcA): one step per configuration context, each advancing that context's base address.
            hal::replay::record(
                replay_range,
                [unpA_partial_face]
                {
                    hal_lib::matmul_unpack_and_advance_synchalf<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        0 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1>(unpA_partial_face);
                    hal_lib::matmul_unpack_and_advance_synchalf<
                        hal::unpack::Engine::Unpacker0,
                        hal_lib::adc::Client::Unpacker0,
                        0 /*Unpacker*/,
                        1 /*Cntx*/,
                        p_gpr_unpack::TILE_SIZE_A,
                        kernel_broadcast_b == 1>(unpA_partial_face);
                });
        }
        else
        {
            static_assert(kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
            // Stream in0 (SrcB), stepping by the kt_dim-scaled tile size in TMP_LO (see _llk_unpack_AB_matmul_).
            hal::replay::record(
                replay_range,
                [unpB_partial_face]
                {
                    hal_lib::matmul_unpack_and_advance_synchalf<
                        hal::unpack::Engine::Unpacker1,
                        hal_lib::adc::Client::Unpacker1,
                        1 /*Unpacker*/,
                        0 /*Cntx*/,
                        p_gpr_unpack::TMP_LO,
                        kernel_broadcast_a == 1>(unpB_partial_face);
                    hal_lib::matmul_unpack_and_advance_synchalf<
                        hal::unpack::Engine::Unpacker1,
                        hal_lib::adc::Client::Unpacker1,
                        1 /*Unpacker*/,
                        1 /*Cntx*/,
                        p_gpr_unpack::TMP_LO,
                        kernel_broadcast_a == 1>(unpB_partial_face);
                });
        }

        // Template 0, A0 only (no B, no A1-A3): the context-0 half of the replay buffer when the mask bit is clear, the
        // context-1 half when it is set. Production also stores 0 into the unused B, A1-A3 and SkipB slots; the HAL stores
        // only the slots the flags enable.
        hal::mop::program(hal::mop::foreach_mask_bit(
            hal::mop::if_clear(hal::replay::get_operation(hal::replay::BufferRange {0 /*start*/, replay_buf_run_len})), // runs when context is 0
            hal::mop::otherwise(
                hal::replay::get_operation(hal::replay::BufferRange {replay_buf_run_len /*start*/, replay_buf_run_len})))); // runs when context is 1
    }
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
 * @tparam Dst: Destination synchronization mode (DstSync::SyncHalf or DstSync::SyncFull); gates CFGSHIFTMASK eligibility.
 * @param transpose: Nonzero to enable within-face (16x16) transpose for SrcA.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB). A tile shorter than 32 rows is unpacked face by face.
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA). A tile shorter than 32 rows is unpacked face by face.
 * @param in0_src_format: L1 data format of in0. Selects the faster address step; the default selects the GPR step, which suits every format.
 * @param in1_src_format: L1 data format of in1. Selects the faster address step; the default selects the GPR step, which suits every format.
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
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t in0_src_format          = to_underlying(DataFormat::Float32),
    const std::uint32_t in1_src_format          = to_underlying(DataFormat::Float32))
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

    if constexpr (Dst == DstSync::SyncFull)
    {
        _llk_unpack_AB_matmul_mop_config_syncfull_<kernel_broadcast_a, kernel_broadcast_b>(
            ct_dim,
            rt_dim,
            kt_dim,
            true /*set_kt_dim*/,
            unpA_partial_face,
            unpB_partial_face,
            in0_src_format,
            in1_src_format,
            in0_tensor_shape.total_row_dim());
    }
    else
    {
        // Store kt_dim to gpr for scaling tile size
        hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), LOWER_HALFWORD(kt_dim));

        _llk_unpack_AB_matmul_mop_config_<kernel_broadcast_a, kernel_broadcast_b, Dst>(ct_dim, rt_dim, in0_tensor_shape, in1_tensor_shape);
    }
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
 * @tparam Dst: Destination synchronization mode (DstSync::SyncHalf or DstSync::SyncFull); enables SyncFull 1x1 direct unpack and address strength reduction.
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
    // Marked likely to keep it in line: out of line, HiFi2 1x1 blocks with k=4 take 1.2% longer.
    if constexpr (Dst == DstSync::SyncFull)
    {
        if (__builtin_expect(ct_dim == 1 && rt_dim == 1, 1))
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

    if constexpr (Dst == DstSync::SyncFull)
    {
        // Under SyncFull without kernel broadcast, strength-reduce per-t L1 address calculation so the inner t-loop
        // executes no 32-bit multiplies and GCC can strength-reduce tile_index_a/tile_index_b across the caller's k-loop.
        constexpr bool strength_reduce_addrs = (kernel_broadcast_a == 0) && (kernel_broadcast_b == 0);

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
        return;
    }

    // SyncHalf keeps a loop of its own: sharing the one above costs an extra jump per step, which slows small k = 1 blocks.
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

        std::uint32_t address_a = base_address_a + offset_address_a;
        std::uint32_t address_b = base_address_b + offset_address_b;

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
    }
}
