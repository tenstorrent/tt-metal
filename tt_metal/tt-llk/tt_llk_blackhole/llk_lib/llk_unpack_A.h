// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_unpack.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace llk_unpack_a_detail
{
template <EltwiseBinaryReuseDestType binary_reuse_dest>
constexpr std::uint32_t dest_reuse_dummy_unpack()
{
    static_assert(binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA || binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB);
    constexpr hal::unpack::Unpacker unpacker = binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? hal::unpack::Unpacker0 : hal::unpack::Unpacker1;
    return unpacker.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
}

} // namespace llk_unpack_a_detail

namespace hal_lib::unpack_A
{
namespace adc = hal::counters::adc;

// UNPACR with thread-override context 0 and the given channel Z increments:
constexpr hal::Operation unpack(const hal::unpack::Engine engine, const std::uint8_t ch0_z, const std::uint8_t ch1_z, const hal::unpack::SrcHandoff handoff)
{
    return hal::unpack::Unpacker {engine}.operation().transfer(hal::unpack::Transfer {
        .increments = {.channel0 = {.z = ch0_z}, .channel1 = {.z = ch1_z}},
        .handoff    = handoff,
    });
}

inline constexpr std::uint32_t unpack_srca = unpack(hal::unpack::Engine::Unpacker0, 1 /*ch0_z*/, 0 /*ch1_z*/, hal::unpack::SrcHandoff::FlipAndSetDataValid);
inline constexpr std::uint32_t unpack_srca_to_dest        = unpack(hal::unpack::Engine::Unpacker0, 1 /*ch0_z*/, 1 /*ch1_z*/, hal::unpack::SrcHandoff::Keep);
inline constexpr std::uint32_t unpack_srca_to_dest_full_tile = unpack(hal::unpack::Engine::Unpacker0, 0 /*ch0_z*/, 0 /*ch1_z*/, hal::unpack::SrcHandoff::Keep);
inline constexpr std::uint32_t unpack_srca_to_dest_column = unpack(hal::unpack::Engine::Unpacker0, 2 /*ch0_z*/, 2 /*ch1_z*/, hal::unpack::SrcHandoff::Keep);
inline constexpr std::uint32_t unpack_srca_to_dest_transpose_of_faces =
    unpack(hal::unpack::Engine::Unpacker0, 2 /*ch0_z*/, 1 /*ch1_z*/, hal::unpack::SrcHandoff::Keep);
inline constexpr std::uint32_t unpack_srcb = unpack(hal::unpack::Engine::Unpacker1, 1 /*ch0_z*/, 0 /*ch1_z*/, hal::unpack::SrcHandoff::FlipAndSetDataValid);
inline constexpr std::uint32_t unpack_srcb_inc_z_0 =
    unpack(hal::unpack::Engine::Unpacker1, 0 /*ch0_z*/, 0 /*ch1_z*/, hal::unpack::SrcHandoff::FlipAndSetDataValid);
// Transpose-of-faces SrcA unpacks: ch0_z += 2 (down a column of faces) or += 1 (2-face tile).
inline constexpr hal::unpack::Transfer unpack_srca_z2 {.increments = {.channel0 = {.z = 2}}, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};
inline constexpr hal::unpack::Transfer unpack_srca_z1 {.increments = {.channel0 = {.z = 1}}, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};

inline constexpr std::uint32_t unpack_srca_set_dvalid =
    hal::unpack::Unpacker0.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
inline constexpr hal::Operation unpack_srcb_set_dvalid =
    hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
inline constexpr std::uint32_t clear_srca = hal::unpack::Unpacker0.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();

// Set srcA ch0_z = 1
inline constexpr hal::Operation srca_set_z_1 = adc::AddrCounter {.channel0 = {.z = 1}}.for_clients<adc::Client::Unpacker0>().operation();
// Set srcB ch0_z = 2
inline constexpr std::uint32_t srcb_set_z_2 = adc::AddrCounter {.channel0 = {.z = 2}}.for_clients<adc::Client::Unpacker1>().operation();
// Set srcB ch0_z = 0
inline constexpr std::uint32_t srcb_clear_z = adc::AddrCounter {.channel0 = {.z = 0}}.for_clients<adc::Client::Unpacker1>().operation();
// SrcA ch0_z = 1, ch1_z = 2
inline constexpr std::uint32_t srca_set_z_1_dest_z_2 =
    adc::AddrCounter {.channel0 = {.z = 1}, .channel1 = {.z = 2}}.for_clients<adc::Client::Unpacker0>().operation();

} // namespace hal_lib::unpack_A

/**
 * @brief Whether @ref _llk_unpack_A_ programs the operand's L1 address into unpacker A (SEC0).
 *
 * Otherwise the address goes to unpacker B (SEC1): a broadcast or acc_to_dest operand's address goes
 * to unpacker B unless DEST is reused as SrcB or the operand is unpacked to DEST. For example,
 * acc_to_dest with DEST_TO_SRCA unpacks the operand to SrcB and moves DEST to SrcA.
 * This only selects the address register; the MOP decides which sources are actually unpacked.
 * @ref _llk_unpack_A_ passes unpack_to_dest = false and checks should_unpack_to_dest itself, since only a
 * 32-bit operand unpacks to DEST; unpack_to_dest = true here means a 32-bit operand.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @tparam acc_to_dest: Accumulate the operand into the dest register rather than overwriting it.
 * @tparam binary_reuse_dest: Reuse dest as a source operand, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 * @return true if the operand's L1 base address goes to unpacker A (SEC0), false if it goes to unpacker B (SEC1).
 */
template <BroadcastType BType, bool acc_to_dest, EltwiseBinaryReuseDestType binary_reuse_dest, bool unpack_to_dest>
constexpr bool _llk_unpack_A_address_on_unpacker_A_()
{
    return ((BType == BroadcastType::NONE) && (!acc_to_dest)) || binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB || unpack_to_dest;
}

/**
 * @brief Whether the unpack A configuration asserts check unpacker B (SEC1) rather than unpacker A (SEC0).
 *
 * Unpacker B is checked only when it both holds the operand's address (see
 * @ref _llk_unpack_A_address_on_unpacker_A_) and unpacks it from L1: broadcasts, and acc_to_dest with
 * DEST_TO_SRCA. Assumes unpack_to_dest implies a 32-bit operand.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @tparam acc_to_dest: Accumulate the operand into the dest register rather than overwriting it.
 * @tparam binary_reuse_dest: Reuse dest as a source operand, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 * @return true if the asserts should check unpacker B (SEC1), false for unpacker A (SEC0).
 */
template <BroadcastType BType, bool acc_to_dest, EltwiseBinaryReuseDestType binary_reuse_dest, bool unpack_to_dest>
constexpr bool _llk_unpack_A_asserts_check_unpacker_B_()
{
    return !_llk_unpack_A_address_on_unpacker_A_<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>() &&
           ((BType != BroadcastType::NONE) || (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA));
}

/**
 * @brief Program the unpacker MOP for a single-operand (A) unpack.
 *
 * Selects the UNPACR instruction sequence based on broadcast type, dest-reuse mode and
 * whether data is unpacked straight to the dest register, covering transpose-of-faces and
 * 32-bit-to-dest paths.
 *
 * @note On the plain path, a face shorter than 16 rows zeroes the unpacker's own SrcA bank before each face,
 * because datacopy moves all 16 rows.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @tparam acc_to_dest: Accumulate the operand into the dest register rather than overwriting it.
 * @tparam binary_reuse_dest: Reuse dest as a source operand, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 * @param transpose_of_faces: Whether faces are reordered (transposed) during the unpack.
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim).
 * @param unpack_src_format: Source data format of the operand in L1.
 * @param unpack_dst_format: Destination data format the operand is converted to.
 */
template <
    BroadcastType BType                          = BroadcastType::NONE,
    bool acc_to_dest                             = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest                          = false>
inline void _llk_unpack_A_mop_config_(
    const bool transpose_of_faces, const ckernel::TensorShape tensor_shape, const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format = 0)
{
    static_assert(
        !((BType != BroadcastType::NONE) && acc_to_dest && (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)), "Not supported configuration!");
    static_assert(
        !(((acc_to_dest) || (binary_reuse_dest != EltwiseBinaryReuseDestType::NONE)) && (unpack_to_dest)),
        "Not supported configuration when unpacking to dest!");
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_A_mop_config_", tensor_shape);
    const std::uint8_t num_faces = tensor_shape.total_num_faces();

    if (should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format))
    {
        if (transpose_of_faces && num_faces == 4)
        {
            const std::uint32_t outerloop = 2;
            const std::uint32_t innerloop = 2;
            hal::mop::program(hal::mop::loop(
                outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_to_dest_transpose_of_faces), hal_lib::unpack_A::srca_set_z_1_dest_z_2));
        }
        else if (BType == BroadcastType::ROW || BType == BroadcastType::SCALAR)
        {
            constexpr std::uint32_t outerloop = BType == BroadcastType::ROW ? 2 : 1;
            constexpr std::uint32_t innerloop = 1;
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_to_dest)));
        }
        else if (BType == BroadcastType::COL)
        {
            constexpr std::uint32_t outerloop = 2;
            constexpr std::uint32_t innerloop = 1;
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_to_dest_column)));
        }
        else if (!transpose_of_faces && BType == BroadcastType::NONE && tensor_shape.face_r_dim == FACE_R_DIM)
        {
            constexpr std::uint32_t outerloop = 1;
            constexpr std::uint32_t innerloop = 1;
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_to_dest_full_tile)));
        }
        else
        {
            const std::uint32_t outerloop     = num_faces;
            constexpr std::uint32_t innerloop = 1;
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_to_dest)));
        }
    }
    else if constexpr (BType == BroadcastType::COL)
    {
        if constexpr (acc_to_dest)
        {
            // The dummy SrcA publication is the same word whether or not dest is reused as SrcA.
            constexpr std::uint32_t innerloop = 1;
            constexpr std::uint32_t outerloop = 2; // TODO: add support for num_faces, add support for dest to srcB
            hal::mop::program(hal::mop::loop(
                outerloop,
                hal_lib::unpack_A::unpack_srcb,
                hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca_set_dvalid, hal_lib::unpack_A::unpack_srca_set_dvalid),
                hal_lib::unpack_A::srcb_set_z_2));
        }
        else
        {
            constexpr std::uint32_t innerloop = 1;
            constexpr std::uint32_t outerloop = 1; // TODO: add support for num_faces
            hal::mop::program(hal::mop::loop(
                outerloop,
                hal_lib::unpack_A::unpack_srca_set_dvalid,
                hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srcb, hal_lib::unpack_A::srcb_set_z_2),
                hal_lib::unpack_A::unpack_srcb));
        }
    }
    else if constexpr (BType == BroadcastType::ROW)
    {
        const std::uint32_t outerloop = tensor_shape.num_faces_r_dim;
        const std::uint32_t innerloop = tensor_shape.num_faces_c_dim;
        if constexpr (acc_to_dest)
        {
            // Publish one dummy SrcA DVALID per tensor face; the word is the same whether or not
            // dest is reused as SrcA.
            hal::mop::program(hal::mop::loop(
                outerloop,
                hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srcb, hal_lib::unpack_A::unpack_srca_set_dvalid),
                hal_lib::unpack_A::srcb_clear_z));
        }
        else
        {
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srcb), hal_lib::unpack_A::srcb_clear_z));
        }
    }
    else if constexpr (BType == BroadcastType::SCALAR)
    {
        // One zeroed SrcA bank per tile serves ELWADD; dest reuse consumes one SrcA bank per face.
        static_assert(
            !acc_to_dest || binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
            "accumulate into dest with broadcast scalar is not supported with dest reuse!");
        constexpr std::uint32_t outerloop = 1;
        constexpr std::uint32_t innerloop = 1;
        hal::mop::program(
            hal::mop::loop(outerloop, hal_lib::unpack_A::unpack_srca_set_dvalid, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srcb_inc_z_0)));
    }
    else
    {
        if (transpose_of_faces)
        {
            constexpr hal::replay::BufferRange replay_range {0 /*start*/, 2 /*count*/};
            hal::replay::record<replay_range>(
                [num_faces]
                {
                    hal::run(hal_lib::unpack_A::unpack_srcb_set_dvalid);
                    if (num_faces > 2)
                    {
                        hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z2>(); // inc srcA ch0_z+=2
                    }
                    else
                    {
                        hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z1>(); // inc srcA ch0_z+=1
                    }
                });

            const std::uint32_t outerloop = num_faces < 4 ? 1 : 2;
            const std::uint32_t innerloop = num_faces < 2 ? 1 : 2;
            // Unpack faces 0/2 && 1/3 to srcA, or 0/1 for 2 face tile. The end op is a NOP unless the tile has a
            // second column of faces.
            hal::mop::program(hal::mop::loop(
                outerloop,
                hal::mop::loop(innerloop, hal::replay::get_operation<replay_range>()),
                num_faces > 2 ? hal_lib::unpack_A::srca_set_z_1 : hal::nop::thread_operation()));
        }
        else
        {
            if constexpr (acc_to_dest)
            {
                // Use unpacker-bank readiness for destination-reuse dummy source publication so
                // unpack can prepare the next bank while math consumes the current bank.
                static constexpr std::uint32_t unpack_srca_reuse =
                    (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA)
                        ? llk_unpack_a_detail::dest_reuse_dummy_unpack<EltwiseBinaryReuseDestType::DEST_TO_SRCA>()
                        : hal_lib::unpack_A::unpack_srca;

                static constexpr std::uint32_t unpack_srcb_reuse =
                    (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
                        ? llk_unpack_a_detail::dest_reuse_dummy_unpack<EltwiseBinaryReuseDestType::DEST_TO_SRCB>()
                        : hal_lib::unpack_A::unpack_srcb;

                const std::uint32_t outerloop     = num_faces;
                constexpr std::uint32_t innerloop = 1;
                hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, unpack_srca_reuse, unpack_srcb_reuse)));
            }
            else
            {
                const std::uint32_t outerloop     = num_faces;
                constexpr std::uint32_t innerloop = 1;
                // Datacopy moves all 16 rows of a face. With a partial face, zero the unpacker's own SrcA bank before
                // each face, so the rows past the face hold zeros and not the previous op's data. One template either
                // way, selecting the ops instead of patching a programmed template, so the function stays small enough to inline.
                const bool partial_face = tensor_shape.face_r_dim < FACE_R_DIM;
                hal::mop::program(hal::mop::loop(
                    outerloop,
                    partial_face ? hal_lib::unpack_A::clear_srca : hal_lib::unpack_A::unpack_srca,
                    partial_face ? hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca, hal_lib::unpack_A::unpack_srcb_set_dvalid)
                                 : hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srcb_set_dvalid)));
            }
        }
    }
}

/**
 * @brief Initialize the unpacker for a single-operand (A) unpack.
 *
 * Configures the within-face transpose register and per-unpacker datum count, then programs
 * the MOP for the requested broadcast/dest-reuse/unpack-to-dest mode.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @tparam acc_to_dest: Accumulate the operand into the dest register rather than overwriting it.
 * @tparam binary_reuse_dest: Reuse dest as a source operand, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 * @param transpose_of_faces: Nonzero to reorder (transpose) faces during the unpack.
 * @param within_face_16x16_transpose: Nonzero to enable the 16x16 within-face transpose (haloize mode).
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim).
 * @param unpack_src_format: Source data format of the operand in L1.
 * @param unpack_dst_format: Destination data format the operand is converted to.
 * @note On the plain path, a face shorter than 16 rows zeroes the unpacker's own SrcA bank before each face
 *       (see @ref _llk_unpack_A_mop_config_).
 * @note Asserted unsupported: COL broadcast on tiles other than 32x32; transpose_of_faces on faces
 *       shorter than 16 rows or on 2-face tiles; within-face transpose without broadcast on faces shorter
 *       than 16 rows or with unpack to dest (any tile); ROW broadcast with unpack to dest on 32x16.
 * @note Call @ref _llk_unpack_A_uninit_ as the matching teardown; it is currently a no-op
 *       because unpacker X counters are reprogrammed by init.
 * @note For BType != NONE, pass the same acc_to_dest as @ref _llk_math_eltwise_unary_datacopy_init_ and
 *       @ref _llk_math_eltwise_unary_datacopy_ on the math thread; a mismatch drops the accumulation or hangs on SrcA.
 * @ref _llk_unpack_A_ is the matching execute call.
 * @ref _llk_math_eltwise_unary_datacopy_init_ is the matching init on the math thread (datacopy/transpose consumer).
 */
template <
    BroadcastType BType                          = BroadcastType::NONE,
    bool acc_to_dest                             = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest                          = false>
// Always inlined: the full-tile unpack-to-dest branch makes the body large enough that GCC would otherwise emit
// an out-of-line constprop clone and pay a call plus lost constant folding in every init.
[[gnu::always_inline]] inline void _llk_unpack_A_init_(
    const std::uint32_t transpose_of_faces          = 0,
    const std::uint32_t within_face_16x16_transpose = 0,
    const ckernel::TensorShape tensor_shape         = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t unpack_src_format           = 0,
    const std::uint32_t unpack_dst_format           = 0)
{
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_A_init_", tensor_shape);
    const std::uint8_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint8_t num_faces  = tensor_shape.total_num_faces();
    LLK_ASSERT(BType != BroadcastType::COL || num_faces == 4, "Unary Broadcast Column requires num_faces == 4 (32x32 only)");
    LLK_ASSERT(transpose_of_faces == 0 || face_r_dim == 16, "Partial faces are not supported for transpose datacopy, face_r_dim must be 16 rows");
    LLK_ASSERT(transpose_of_faces == 0 || num_faces == 4 || num_faces == 1, "Transpose requires num_faces == 4 or 1 (32x32 and 16x16 only)");
    // Within-face transpose with 32-bit unpack to dest is not supported (ttsim rejects it; WH gives wrong
    // output); transpose_init transposes within faces on the math thread instead.
    LLK_ASSERT(
        within_face_16x16_transpose == 0 || !should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format),
        "Within-face transpose is not supported with unpack to dest; use transpose_init");
    // Within-face transpose swaps rows and columns of a 16x16 face; asserted to match WH, where a face with
    // fewer rows gives wrong output. Broadcast MOPs read L1 through SrcB, which the transpose does not touch.
    LLK_ASSERT(BType != BroadcastType::NONE || within_face_16x16_transpose == 0 || face_r_dim == MAX_FACE_R_DIM, "Within-face transpose requires 16-row faces");
    LLK_ASSERT(
        is_unpacker_format_conversion_supported_dest(static_cast<DataFormat>(unpack_src_format), static_cast<DataFormat>(unpack_dst_format), unpack_to_dest),
        "Unsupported unpacker format conversion.");
    // The unpack-to-dest ROW MOP copies row 0 of faces 0 and 1 into dest faces 0 and 1; on a 32x16
    // tile face 1 is the bottom face, so its half of the output takes the wrong row (same MOP as WH).
    LLK_ASSERT(
        !(BType == BroadcastType::ROW && should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format) &&
          is_tensor_shape_2x1_face_grid(tensor_shape)),
        "Row broadcast with unpack to dest does not support 32x16 tiles");

    namespace cfg = hal::cfg;

    // Set transpose register to prevent state pollution
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(within_face_16x16_transpose);

    // x-start/x-end is per-unpacker state, so program it on exactly the unpacker(s) the MOP issues a
    // real (non-ZEROSRC) UNPACR against; a zeroed source does not read L1, so its X counter is unused.
    // The unpack-to-dest (SrcA) path is only taken when the input is actually 32-bit; otherwise the MOP
    // falls through to the normal/broadcast path, so gate on the same predicate as should_unpack_to_dest(),
    // which the MOP uses. Each operand's is_32bit_input() is combined with a bitwise AND so the two failing
    // checks share one branch; with should_unpack_to_dest() GCC duplicates the face_r_dim switch per check.
    const bool src_32bit = is_32bit_input(unpack_src_format, unpack_src_format);
    const bool dst_32bit = is_32bit_input(unpack_dst_format, unpack_dst_format);
    if (unpack_to_dest && (src_32bit & dst_32bit))
    {
        // SrcA -> dest. ROW and SCALAR broadcast only unpack a single row; everything else a full face.
        if constexpr (BType == BroadcastType::ROW || BType == BroadcastType::SCALAR)
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(1);
        }
        else if (BType == BroadcastType::NONE && !transpose_of_faces && face_r_dim == FACE_R_DIM)
        {
            // One UNPACR covers all faces: X end is the last datum of the tile (up to 1023, within the X counter).
            LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
            TT_SETADCXX(p_setadc::UNP_A, num_faces * FACE_R_DIM * FACE_C_DIM - 1 /*x_end*/, 0x0 /*x_start*/);
        }
        else
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(face_r_dim);
        }
    }
    else
    {
        //   plain datacopy            -> SrcA           (unpacker A)
        //   acc_to_dest, no reuse      -> SrcA and SrcB  (both)
        //   acc_to_dest DEST_TO_SRCA   -> SrcB only      (SrcA comes from DEST, e.g. hardswish x*hardsigmoid(x))
        //   acc_to_dest DEST_TO_SRCB   -> SrcA only      (SrcB comes from DEST)
        //   broadcast                  -> SrcB
        constexpr bool reads_srca       = (BType == BroadcastType::NONE) && !(acc_to_dest && binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA);
        constexpr bool reads_srcb       = (BType != BroadcastType::NONE) || (acc_to_dest && binary_reuse_dest != EltwiseBinaryReuseDestType::DEST_TO_SRCB);
        constexpr std::uint32_t UNP_SEL = (reads_srca && reads_srcb) ? p_setadc::UNP_AB : (reads_srca ? p_setadc::UNP_A : p_setadc::UNP_B);
        hal_lib::config_unpacker_x_end<UNP_SEL>(face_r_dim);
    }

    _llk_unpack_A_mop_config_<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>(
        transpose_of_faces > 0, tensor_shape, unpack_src_format, unpack_dst_format);
}

/**
 * @brief No-op teardown after single-operand (A) unpacking.
 *
 * The unpacker x-start/x-end (datum-count) state is transient and reprogrammed by each operation's
 * init (see tt-llk#1036), so there is nothing to restore here.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @note Call @ref _llk_unpack_A_init_ with matching template args before this function.
 */
template <BroadcastType BType = BroadcastType::NONE>
inline void _llk_unpack_A_uninit_()
{
}

/**
 * @brief Unpack a single tile (operand A) from L1 into the SrcA/SrcB or dest register.
 *
 * Programs the operand base address into the active config context, synchronizes with the
 * unpacker via semaphores, and runs the configured MOP. When unpacking 32-bit datums to dest,
 * also manages the dest write address and completion handshake.
 *
 * @tparam BType: Broadcast type, values = <NONE/COL/ROW/SCALAR>
 * @tparam acc_to_dest: Accumulate the operand into the dest register rather than overwriting it.
 * @tparam binary_reuse_dest: Reuse dest as a source operand, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 * @param address: L1 address of the source tile.
 * @param unpack_src_format: Source data format of the operand in L1.
 * @param unpack_dst_format: Destination data format the operand is converted to.
 * @note Call @ref _llk_unpack_A_init_ with matching template args before this function, and
 *       @ref _llk_unpack_A_uninit_ after it as the matching teardown (currently a no-op).
 * @note With unpack_to_dest, a 32-bit input and BType != NONE, this also hands the math thread one SrcB bank
 *       per tile; only @ref _llk_math_eltwise_unary_datacopy_ with the same BType releases it.
 * @note For BType != NONE, pass the same acc_to_dest as @ref _llk_math_eltwise_unary_datacopy_init_ and
 *       @ref _llk_math_eltwise_unary_datacopy_ on the math thread; a mismatch drops the accumulation or hangs on SrcA.
 * @ref _llk_math_eltwise_unary_datacopy_ on the math thread consumes the tile unpacked here.
 */
template <
    BroadcastType BType                          = BroadcastType::NONE,
    bool acc_to_dest                             = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest                          = false>
inline void _llk_unpack_A_(const std::uint32_t address, const std::uint32_t unpack_src_format = 0, const std::uint32_t unpack_dst_format = 0)
{
    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;
    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");

    // Clear z/w start counters
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    // Program srcA and srcB base addresses
    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // Wait for free context
    hal_lib::wait_for_next_context(2);

    // Set upk0/1 L1 read addr. unpack_to_dest moves the address to unpacker A only for a 32-bit operand: any other
    // takes the SrcA/SrcB path the MOP was programmed with (see should_unpack_to_dest in _llk_unpack_A_init_)
    if (_llk_unpack_A_address_on_unpacker_A_<BType, acc_to_dest, binary_reuse_dest, false /*unpack_to_dest*/>() ||
        should_unpack_to_dest(unpack_to_dest, unpack_src_format, unpack_dst_format))
    {
        bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);
    }
    else
    {
        bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[1].Cntx[0].Base, hcfg::Unpacker[1].Cntx[1].Base>(unp_cfg_context, address);
    }

    // Trisc::SEMPOST for context acquire
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    if constexpr (unpack_to_dest)
    {
        if (is_32bit_input(unpack_src_format, unpack_dst_format))
        {
            hal_lib::set_unpack_to_dest_write_addr(unp_cfg_context);
            hal_lib::wait_for_dest_available();
        }
    }

    // Stall unpacker until pending CFG writes from Trisc have completed
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    // Run MOP
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    if constexpr (unpack_to_dest && (BType != BroadcastType::NONE))
    {
        if (is_32bit_input(unpack_src_format, unpack_dst_format))
        {
            // The math side broadcasts the tile in DEST through SrcB (MOVD2B/MOVB2D), so hand it a SrcB bank.
            // SETDVALID from the math thread is unsupported on Blackhole.
            hal::run(hal_lib::unpack_A::unpack_srcb_set_dvalid);
        }
    }

    if (unpack_to_dest)
    {
        if (is_32bit_input(unpack_src_format, unpack_dst_format))
        {
            hal_lib::unpack_to_dest_tile_done(unp_cfg_context);
        }
    }

    // T6::SEMGET for context release, after unpack_to_dest_tile_done's config writes so that
    // configure_unpack_AB's wait_for_idle also waits for them
    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    // Switch unpacker config context
    hal_lib::switch_config_context_branched(unp_cfg_context);
}
