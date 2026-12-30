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

// One replay-buffer step of the streamed operand: unpack, then (unless kernel broadcast pins the tile) advance the base
// address of configuration context Cntx by the step held in scratch section Scratch (CFGSHIFTMASK).
template <hal::unpack::Engine E, adc::Client C, std::uint32_t Unpacker, std::uint32_t Cntx, hal::cfg::ScratchSec Scratch, bool KernelBroadcast>
inline __attribute__((always_inline)) void matmul_unpack_and_advance(const bool partial_face)
{
    namespace cfg = hal::cfg;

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
    }
    else
    {
        cfg::add_scratch<cfg::Unpacker[Unpacker].Cntx[Cntx].Base, cfg::Sec::S0, Scratch, cfg::WrcfgCompletion::Deferred>();
    }
    // Lets the config write land before the next unpack reads the base.
    hal::nop::thread();
}

} // namespace hal_lib

// Instruction counts of the step loads below, which _llk_unpack_AB_matmul_mop_config_ records in the replay buffer.
// Each must equal the number of instructions its helper issues, or every MOP REPLAY window shifts.
constexpr std::uint32_t MATMUL_SRCA_STEP_LOAD_LEN = 2;
constexpr std::uint32_t MATMUL_SRCB_STEP_LOAD_LEN = 3;
// The STALLWAIT(STALL_UNPACK, TRISC_CFG) recorded after the step load, ahead of the MOP body.
constexpr std::uint32_t MATMUL_TRISC_CFG_STALL_LEN = 1;

/**
 * @brief Replay-buffer length of the sequence _llk_unpack_AB_matmul_ issues before each MOP: the streamed
 * operand's step load (none under kernel broadcast of that operand) and the unpack stall on TRISC config writes.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @tparam reuse_a: Whether operand A is reused and operand B (SrcA) streamed (ct_dim >= rt_dim).
 */
template <std::uint32_t kernel_broadcast_a, std::uint32_t kernel_broadcast_b, bool reuse_a>
constexpr std::uint32_t _llk_unpack_AB_matmul_pre_mop_len_()
{
    if constexpr (reuse_a)
    {
        return (kernel_broadcast_b == 1 ? 0 : MATMUL_SRCA_STEP_LOAD_LEN) + MATMUL_TRISC_CFG_STALL_LEN;
    }
    else
    {
        return (kernel_broadcast_a == 1 ? 0 : MATMUL_SRCB_STEP_LOAD_LEN) + MATMUL_TRISC_CFG_STALL_LEN;
    }
}

/**
 * @brief Load the per-tile SrcA L1 step of the matmul unpack: SCRATCH_SEC0 = TILE_SIZE_A, stream-ordered.
 *
 * The matmul MOP advances the streamed SrcA base with CFGSHIFTMASK (base += SCRATCH_SEC0), so the step
 * is taken from TILE_SIZE_A as it is when this runs. @ref _llk_unpack_AB_matmul_ replays this before each MOP.
 * @note Must issue exactly MATMUL_SRCA_STEP_LOAD_LEN instructions.
 */
inline void _llk_unpack_AB_matmul_load_srca_step_()
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
}

/**
 * @brief Load the per-tile SrcB L1 step of the matmul unpack: SCRATCH_SEC1 = TILE_SIZE_B * KT_DIM, stream-ordered.
 *
 * The matmul MOP advances the streamed SrcB base with CFGSHIFTMASK (base += SCRATCH_SEC1), so the step
 * is taken from TILE_SIZE_B and KT_DIM as they are when this runs. @ref _llk_unpack_AB_matmul_ replays this
 * before each MOP.
 * @note Must issue exactly MATMUL_SRCB_STEP_LOAD_LEN instructions.
 */
inline void _llk_unpack_AB_matmul_load_srcb_step_()
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S1, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP_LO>());
}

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
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
inline void _llk_unpack_AB_matmul_mop_config_(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const ckernel::TensorShape in0_tensor_shape, const ckernel::TensorShape in1_tensor_shape)
{
    // in0/inA - loaded to SrcB
    // in1/inB - loaded to SrcA
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in1_tensor_shape);
    const bool unpA_partial_face = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    const bool reuse_a                      = ct_dim >= rt_dim;
    const std::uint32_t replay_buf_prog_len = (reuse_a && unpA_partial_face) ? 12 : ((!reuse_a && unpB_partial_face) ? 12 : 6);
    const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;
    // The replay buffer starts with what _llk_unpack_AB_matmul_ replays before each MOP, then holds the MOP body.
    const std::uint32_t pre_mop_len = reuse_a ? _llk_unpack_AB_matmul_pre_mop_len_<kernel_broadcast_a, kernel_broadcast_b, true>()
                                              : _llk_unpack_AB_matmul_pre_mop_len_<kernel_broadcast_a, kernel_broadcast_b, false>();

    const hal::replay::BufferRange replay_range {0 /*start*/, pre_mop_len + replay_buf_prog_len};
    if (reuse_a)
    {
        static_assert(kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
        // Stream in1 (SrcA): one step per configuration context, each advancing that context's base address.
        hal::replay::record(
            replay_range,
            [unpA_partial_face]
            {
                if constexpr (kernel_broadcast_b != 1)
                {
                    _llk_unpack_AB_matmul_load_srca_step_();
                }
                // Stall unpacker until pending CFG writes from Trisc have completed (MATMUL_TRISC_CFG_STALL_LEN instructions)
                hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::RiscvAccessProcessed>();

                hal_lib::matmul_unpack_and_advance<
                    hal::unpack::Engine::Unpacker0,
                    hal_lib::adc::Client::Unpacker0,
                    0 /*Unpacker*/,
                    0 /*Cntx*/,
                    hal::cfg::ScratchSec::S0,
                    kernel_broadcast_b == 1>(unpA_partial_face);
                hal_lib::matmul_unpack_and_advance<
                    hal::unpack::Engine::Unpacker0,
                    hal_lib::adc::Client::Unpacker0,
                    0 /*Unpacker*/,
                    1 /*Cntx*/,
                    hal::cfg::ScratchSec::S0,
                    kernel_broadcast_b == 1>(unpA_partial_face);
            });
    }
    else
    {
        static_assert(kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
        // Stream in0 (SrcB), stepping by the kt_dim-scaled tile size (see _llk_unpack_AB_matmul_load_srcb_step_).
        hal::replay::record(
            replay_range,
            [unpB_partial_face]
            {
                if constexpr (kernel_broadcast_a != 1)
                {
                    _llk_unpack_AB_matmul_load_srcb_step_();
                }
                // Stall unpacker until pending CFG writes from Trisc have completed (MATMUL_TRISC_CFG_STALL_LEN instructions)
                hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::RiscvAccessProcessed>();

                hal_lib::matmul_unpack_and_advance<
                    hal::unpack::Engine::Unpacker1,
                    hal_lib::adc::Client::Unpacker1,
                    1 /*Unpacker*/,
                    0 /*Cntx*/,
                    hal::cfg::ScratchSec::S1,
                    kernel_broadcast_a == 1>(unpB_partial_face);
                hal_lib::matmul_unpack_and_advance<
                    hal::unpack::Engine::Unpacker1,
                    hal_lib::adc::Client::Unpacker1,
                    1 /*Unpacker*/,
                    1 /*Cntx*/,
                    hal::cfg::ScratchSec::S1,
                    kernel_broadcast_a == 1>(unpB_partial_face);
            });
    }

    // Template 0, A0 only (no B, no A1-A3): the context-0 half of the replay buffer when the mask bit is clear, the
    // context-1 half when it is set. Production also stores 0 into the unused B, A1-A3 and SkipB slots; the HAL stores
    // only the slots the flags enable.
    hal::mop::program(hal::mop::foreach_mask_bit(
        hal::mop::if_clear(hal::replay::get_operation(hal::replay::BufferRange {pre_mop_len /*start*/, replay_buf_run_len})), // runs when context is 0
        hal::mop::otherwise(
            hal::replay::get_operation(hal::replay::BufferRange {pre_mop_len + replay_buf_run_len /*start*/, replay_buf_run_len})))); // runs when context is 1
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
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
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

    // Store kt_dim to gpr for scaling tile size
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::KT_DIM>(), LOWER_HALFWORD(kt_dim));

    _llk_unpack_AB_matmul_mop_config_<kernel_broadcast_a, kernel_broadcast_b>(ct_dim, rt_dim, in0_tensor_shape, in1_tensor_shape);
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
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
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
    const bool reuse_a             = ct_dim >= rt_dim;
    const std::uint32_t t_dim      = reuse_a ? rt_dim : ct_dim;
    // Only one operand is unpacked here (in0 when reusing A, else in1). One flag instead of two keeps the TRISC
    // loop free of extra live registers.
    const bool partial_face = ckernel::matmul_unpack_face_by_face(reuse_a ? in0_tensor_shape : in1_tensor_shape);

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

        // Replay the streamed operand's SCRATCH_SEC step load and the unpack stall on the config writes above, both
        // recorded by the init: the step comes from the tile sizes in effect now, so a SrcA/SrcB reconfig after the init
        // and another op's use of the scratch register (8-bit tilize, custom_mm) are honored. Reloading it before every
        // MOP, not only the first, measured faster on Blackhole for calls with more than one MOP.
        if (reuse_a)
        {
            hal::replay::run<hal::replay::BufferRange {0 /*start*/, _llk_unpack_AB_matmul_pre_mop_len_<kernel_broadcast_a, kernel_broadcast_b, true>()}>();
        }
        else
        {
            hal::replay::run<hal::replay::BufferRange {0 /*start*/, _llk_unpack_AB_matmul_pre_mop_len_<kernel_broadcast_a, kernel_broadcast_b, false>()}>();
        }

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
