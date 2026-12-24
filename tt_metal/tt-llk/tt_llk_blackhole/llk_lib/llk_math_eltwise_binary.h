// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

namespace hal_lib
{

/*************************************************************************
 * Common Helpers
 *************************************************************************/

template <BroadcastType bcast_type>
constexpr hal::fpu::SrcBBroadcast srcb_broadcast()
{
    return (bcast_type == BroadcastType::COL)      ? hal::fpu::SrcBBroadcast::Column
           : (bcast_type == BroadcastType::ROW)    ? hal::fpu::SrcBBroadcast::Row
           : (bcast_type == BroadcastType::SCALAR) ? hal::fpu::SrcBBroadcast::Scalar
                                                   : hal::fpu::SrcBBroadcast::None;
}

// p_setrwc::CLR_A / CLR_AB as SETRWC flip / ELW source release.
template <BroadcastType bcast_type>
inline constexpr hal::fpu::SourceRelease CLR_SRC_RELEASE =
    (bcast_type == BroadcastType::COL || bcast_type == BroadcastType::SCALAR) ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::Both;

template <BroadcastType bcast_type>
inline constexpr rwc::Src CLR_SRC_FLIP = (bcast_type == BroadcastType::COL || bcast_type == BroadcastType::SCALAR) ? rwc::Src::A : (rwc::Src::A | rwc::Src::B);

/**
 * @brief Program the four address-mod slots used by eltwise binary MOPs (per-row, no-op, fidelity-step, face-step).
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, MathFidelity math_fidelity>
inline void eltwise_binary_configure_addrmod()
{
    static_assert(
        math_fidelity == MathFidelity::LoFi || eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise multiply");
    static_assert(
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
            (eltwise_binary_type == EltwiseBinaryType::ELWMUL),
        "eltwise_binary_type must be ELWADD, ELWSUB, or ELWMUL");

    constexpr std::uint32_t fidelity_increment = is_high_fidelity(math_fidelity) ? 1 : 0;
    constexpr std::uint8_t srcb_incr           = (bcast_type == BroadcastType::NONE || bcast_type == BroadcastType::COL) ? MAX_FPU_ROWS : 0;

    // Each ELW consumes MAX_FPU_ROWS rows of SrcA, SrcB (unless broadcast) and Dest.
    constexpr addr_mod::Math step_rows {.srca = {.incr = MAX_FPU_ROWS}, .srcb = {.incr = srcb_incr}, .dest = {.incr = MAX_FPU_ROWS}};
    constexpr addr_mod::Math hold {};
    // Last ELW of a fidelity phase: rewind the sources and Dest to the face start, next phase.
    constexpr addr_mod::Math next_fidelity_phase {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
    // Last ELW of the last phase: rewind the sources, move Dest on and make it the new CR, reset the phase.
    constexpr addr_mod::Math next_rows_reset_fidelity {
        .srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = MAX_FPU_ROWS, .c2cr = 1}, .fidelity = {.clr = 1}};

    addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
    addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
    addr_mod::set<hal::AddressModifier::AddrMod2, next_fidelity_phase>();
    addr_mod::set<hal::AddressModifier::AddrMod3, next_rows_reset_fidelity>();
}

/**
 * @brief Build the encoded FPU instruction (ELWADD/ELWSUB/ELWMUL) for the given binary op type.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>; selects the instruction's SrcB broadcast mode.
 * @param clr_src: Source release (p_setrwc::CLR_* as SourceRelease).
 * @param acc_to_dest: Accumulate result into dest instead of overwriting.
 * @param addr_mod: Address-mod slot the instruction uses.
 * @return The encoded instruction word.
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type>
inline std::uint32_t eltwise_binary_func(const hal::fpu::SourceRelease clr_src, const std::uint8_t acc_to_dest, const hal::AddressModifier addr_mod)
{
    static_assert(
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
            (eltwise_binary_type == EltwiseBinaryType::ELWMUL),
        "eltwise_binary_type must be ELWADD, ELWSUB, or ELWMUL");

    constexpr hal::fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? hal::fpu::EltwiseOperation::Add
                                                     : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? hal::fpu::EltwiseOperation::Subtract
                                                                                                          : hal::fpu::EltwiseOperation::Multiply;
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = operation,
        .broadcast        = srcb_broadcast<bcast_type>(),
        .dest_write       = acc_to_dest ? hal::fpu::DestWriteMode::Accumulate : hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = addr_mod,
        .release          = clr_src});
}

namespace detail
{
// Moves SrcA/SrcB/Dest counters 8 more rows (partial-face padding to 16-row spacing).
inline constexpr std::uint32_t PARTIAL_FACE_INCRWC =
    rwc::MathCounter {.src_a = rwc::Increment(MAX_FPU_ROWS), .src_b = rwc::Increment(MAX_FPU_ROWS), .dest = rwc::Increment(MAX_FPU_ROWS)}.operation();

// Programs the eltwise binary MOP shared by the standard and the dest-reuse configurators (they differ only in the
// outer loop count). The partial-face branch is folded into the loop's second op so the program() is emitted once.
// start_op (ELWADD/ELWSUB only) runs before each face; the MOP skips it when it is a NOP.
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, MathFidelity math_fidelity>
inline void program_eltwise_binary_mop(
    const std::uint32_t outerloop,
    const std::uint32_t acc_to_dest,
    const ckernel::TensorShape tensor_shape,
    const std::uint32_t start_op = hal::nop::thread_operation())
{
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    // Inner loop: number of MAX_FPU_ROWS (8-row) operations per face
    // Even if face_r_dim < 16, we still process at least 1 inner loop iteration
    const std::uint8_t innerloop = tensor_shape.face_r_dim > MAX_FPU_ROWS ? (tensor_shape.face_r_dim >> MAX_FPU_ROWS_LOG2) : 1;

    // Scalar and Col broadcast should not Clear B within a MOP - B is cleared outside of MOP
    constexpr auto CLR_SRC = CLR_SRC_RELEASE<bcast_type>;
    constexpr std::uint32_t end_op =
        rwc::MathCounter {.src_a = rwc::AdvanceAndReset(0), .src_b = rwc::AdvanceAndReset(0), .flip = CLR_SRC_FLIP<bcast_type>}.operation();

    // Partial faces: INCRWC moves the counters 8 more rows, keeping 16-row face spacing. As the body's last op it is
    // also both last-iteration ops; with one inner iteration every iteration is the last, so an ELW op there would
    // run a second time on the stale rows 8-15.
    const std::uint32_t second_op = (tensor_shape.face_r_dim <= MAX_FPU_ROWS) ? PARTIAL_FACE_INCRWC : hal::nop::thread_operation();

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        const std::uint32_t elw =
            eltwise_binary_func<eltwise_binary_type, bcast_type>(hal::fpu::SourceRelease::None, acc_to_dest, hal::AddressModifier::AddrMod0);
        hal::mop::program(hal::mop::loop(outerloop, start_op, hal::mop::loop(innerloop, elw, second_op), end_op));
    }
    else
    {
        const std::uint32_t elw =
            eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod0);
        if constexpr (high_fidelity)
        {
            // No end op: HiFi partial face advancement is handled by runtime INCRWC between face MOP runs,
            // NOT by end_op (which would incorrectly advance dest between fidelity phases)
            hal::mop::program(hal::mop::loop(to_underlying(math_fidelity), hal::mop::loop(innerloop, elw))
                                  .patch(
                                      hal::mop::last_outer,
                                      eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(CLR_SRC, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod3))
                                  .patch(
                                      hal::mop::last_inner,
                                      eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(
                                          hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod2)));
        }
        else
        {
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, elw, second_op), end_op));
        }
    }
}
} // namespace detail

/*************************************************************************
 * Eltwise Binary Standard (No Dest Reuse)
 *************************************************************************/

/**
 * @brief Configure MOP for standard eltwise binary operations (no dest reuse).
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param acc_to_dest: Accumulate result to destination register instead of overwriting
 * @param tensor_shape: Tensor shape describing tile dimensions
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, MathFidelity math_fidelity = MathFidelity::LoFi, bool is_fp32_dest_acc_en = false>
inline void eltwise_binary_configure_mop_standard(const std::uint32_t acc_to_dest, const ckernel::TensorShape tensor_shape)
{
    static_assert(
        math_fidelity == MathFidelity::LoFi || eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise multiply");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("eltwise_binary_configure_mop_standard", tensor_shape);
    const std::uint32_t face_r_dim      = tensor_shape.face_r_dim;
    const std::uint32_t num_faces       = tensor_shape.total_num_faces();
    const std::uint32_t num_faces_c_dim = tensor_shape.num_faces_c_dim;

    if constexpr (bcast_type == BroadcastType::NONE && !is_fp32_dest_acc_en)
    {
        constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
        constexpr auto CLR_SRC = CLR_SRC_RELEASE<bcast_type>;
        constexpr std::uint32_t end_op =
            rwc::MathCounter {.src_a = rwc::AdvanceAndReset(0), .src_b = rwc::AdvanceAndReset(0), .flip = CLR_SRC_FLIP<bcast_type>}.operation();

        if (face_r_dim == FACE_R_DIM)
        {
            const std::uint8_t full_innerloop = num_faces * (face_r_dim >> MAX_FPU_ROWS_LOG2);
            if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
            {
                const std::uint32_t elw =
                    eltwise_binary_func<eltwise_binary_type, bcast_type>(hal::fpu::SourceRelease::None, acc_to_dest, hal::AddressModifier::AddrMod0);
                hal::mop::program(hal::mop::loop(1, hal::nop::thread_operation(), hal::mop::loop(full_innerloop, elw, hal::nop::thread_operation()), end_op));
            }
            else
            {
                const std::uint32_t elw =
                    eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod0);
                if constexpr (high_fidelity)
                {
                    hal::mop::program(hal::mop::loop(to_underlying(math_fidelity), hal::mop::loop(full_innerloop, elw))
                                          .patch(
                                              hal::mop::last_outer,
                                              eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(CLR_SRC, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod3))
                                          .patch(
                                              hal::mop::last_inner,
                                              eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(
                                                  hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod2)));
                }
                else
                {
                    hal::mop::program(hal::mop::loop(1, hal::mop::loop(full_innerloop, elw, hal::nop::thread_operation()), end_op));
                }
            }
            return;
        }
        else if (face_r_dim <= MAX_FPU_ROWS)
        {
            if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
            {
                const std::uint32_t elw =
                    eltwise_binary_func<eltwise_binary_type, bcast_type>(hal::fpu::SourceRelease::None, acc_to_dest, hal::AddressModifier::AddrMod0);
                hal::mop::program(hal::mop::loop(num_faces, hal::nop::thread_operation(), hal::mop::loop(1, elw, detail::PARTIAL_FACE_INCRWC), hal::nop::thread_operation()));
            }
            else
            {
                const std::uint32_t elw =
                    eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod0);
                if constexpr (high_fidelity)
                {
                    hal::mop::program(hal::mop::loop(to_underlying(math_fidelity), hal::mop::loop(1, elw))
                                          .patch(
                                              hal::mop::last_outer,
                                              eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod3))
                                          .patch(
                                              hal::mop::last_inner,
                                              eltwise_binary_func<EltwiseBinaryType::ELWMUL, bcast_type>(
                                                  hal::fpu::SourceRelease::None, 0 /*acc_to_dest*/, hal::AddressModifier::AddrMod2)));
                }
                else
                {
                    hal::mop::program(hal::mop::loop(num_faces, hal::mop::loop(1, elw, detail::PARTIAL_FACE_INCRWC), hal::nop::thread_operation()));
                }
            }
            return;
        }
    }

    // Outer loop depends on broadcast type:
    // - COL broadcast: MOP processes num_faces_c_dim faces (one row of faces); runtime calls MOP num_faces_r_dim times
    // - Other broadcasts: MOP processes all num_faces in one call
    const std::uint32_t outerloop = (bcast_type == BroadcastType::COL) ? num_faces_c_dim : num_faces;

    detail::program_eltwise_binary_mop<eltwise_binary_type, bcast_type, math_fidelity>(outerloop, acc_to_dest, tensor_shape);
}

/**
 * @brief Initialize FPU for standard elementwise binary operations (no dest reuse).
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param acc_to_dest: Accumulate result to destination register instead of overwriting
 * @note @ref _llk_math_eltwise_binary_standard_ runs the configured op with matching template args.
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType src_b_bcast_type, MathFidelity math_fidelity = MathFidelity::LoFi, bool is_fp32_dest_acc_en = false>
inline void _llk_math_eltwise_binary_standard_init_(const ckernel::TensorShape tensor_shape, const std::uint32_t acc_to_dest)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_standard_init_", tensor_shape);

    eltwise_binary_configure_addrmod<eltwise_binary_type, src_b_bcast_type, math_fidelity>();
    eltwise_binary_configure_mop_standard<eltwise_binary_type, src_b_bcast_type, math_fidelity, is_fp32_dest_acc_en>(acc_to_dest, tensor_shape);

    enable_src_dvalid_clear();

    reset_counters_abd_f();
}

/**
 * @brief Perform standard elementwise binary operation (no dest reuse): Output = SrcA [+, -, *] SrcB.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Enable FP32 mode in destination register
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param dst_index: Tile index into the destination register
 * @note Call @ref _llk_math_eltwise_binary_standard_init_ with matching template args before this function.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity = MathFidelity::LoFi>
inline void _llk_math_eltwise_binary_standard_(const ckernel::TensorShape tensor_shape, std::uint32_t dst_index)
{
    static_assert(
        math_fidelity == MathFidelity::LoFi || eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise multiply");
    static_assert(
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
            (eltwise_binary_type == EltwiseBinaryType::ELWMUL),
        "eltwise_binary_type must be ELWADD, ELWSUB, or ELWMUL");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_standard_", tensor_shape);
    const std::uint32_t num_faces_r_dim = tensor_shape.num_faces_r_dim;
    constexpr bool high_fidelity        = is_high_fidelity(math_fidelity);

    // Dest counter always jumps by 32x32 tile spacing regardless of actual tile size
    set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        if constexpr (src_b_bcast_type == BroadcastType::NONE && !is_fp32_dest_acc_en)
        {
            const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
            if (face_r_dim == FACE_R_DIM)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
            else
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                rwc::set<rwc::MathCounter {.flip = rwc::Src::A | rwc::Src::B}>();
            }
        }
        else if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // COL broadcast: MOP processes num_faces_c_dim faces (one row of faces); runtime calls it once per row of
            // faces, with CLR_B after each row to allow the next B column to be loaded
#pragma GCC unroll 0
            for (std::uint32_t face_row = 0; face_row < num_faces_r_dim; face_row++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                rwc::set<rwc::MathCounter {.flip = rwc::Src::B}>();
            }
        }
        else
        {
            // NONE/ROW/SCALAR: MOP handles all faces in one call
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
            }
        }
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        if constexpr (src_b_bcast_type == BroadcastType::NONE && !is_fp32_dest_acc_en)
        {
            const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
            if (face_r_dim == FACE_R_DIM)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
            else
            {
                if constexpr (high_fidelity)
                {
                    const std::uint32_t num_faces = tensor_shape.total_num_faces();
#pragma GCC unroll 0
                    for (std::uint32_t i = 0; i < num_faces; i++)
                    {
                        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                        rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(MAX_FPU_ROWS), .flexible = rwc::Encoding::Incrwc}>();
                    }
                    rwc::set<rwc::MathCounter {.flip = rwc::Src::A | rwc::Src::B}>();
                }
                else
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                    rwc::set<rwc::MathCounter {.flip = rwc::Src::A | rwc::Src::B}>();
                }
            }
        }
        else if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // COL broadcast: MOP processes fidelity phases for one face (HiFi) or all face columns (LoFi)
            const std::uint32_t num_faces_c_dim = tensor_shape.num_faces_c_dim;
            const std::uint32_t fidelity_loop   = high_fidelity ? num_faces_c_dim : 1;
#pragma GCC unroll 0
            for (std::uint32_t face_row = 0; face_row < num_faces_r_dim; face_row++)
            {
#pragma GCC unroll 0
                for (std::uint32_t i = 0; i < fidelity_loop; i++)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                    if constexpr (high_fidelity)
                    {
                        if (tensor_shape.face_r_dim <= MAX_FPU_ROWS)
                        {
                            rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(MAX_FPU_ROWS), .flexible = rwc::Encoding::Incrwc}>();
                        }
                    }
                    // LoFi: MOP handles face spacing internally via loop_op1, no runtime INCRWC needed
                }
                rwc::set<rwc::MathCounter {.flip = rwc::Src::B}>();
            }
        }
        else
        {
            // NONE/ROW/SCALAR: MOP handles all faces, fidelity requires multiple runs
            const std::uint32_t num_faces     = tensor_shape.total_num_faces();
            const std::uint32_t fidelity_loop = high_fidelity ? num_faces : 1;
#pragma GCC unroll 0
            for (std::uint32_t i = 0; i < fidelity_loop; i++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                if constexpr (high_fidelity)
                {
                    if (tensor_shape.face_r_dim <= MAX_FPU_ROWS)
                    {
                        rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(MAX_FPU_ROWS), .flexible = rwc::Encoding::Incrwc}>();
                    }
                }
            }
            if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
            }
        }
    }
    clear_dst_reg_addr();
}

/*************************************************************************
 * Eltwise Binary WITH Dest Reuse
 *************************************************************************/

/**
 * @brief Move one face of the destination register into a source register (SrcA or SrcB) for dest-reuse ops.
 *
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <DEST_TO_SRCA/DEST_TO_SRCB>
 */
template <EltwiseBinaryReuseDestType binary_reuse_dest>
inline void eltwise_binary_reuse_dest_as_src()
{
    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA)
    {
        move_d2a_fixed_face<hal::AddressModifier::AddrMod1>();
    }
    else if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        move_d2b_fixed_face<hal::AddressModifier::AddrMod1>();
    }
}

namespace detail
{
// ZEROACC one-row mode for rows Rows..., spelled out at compile time so every row index is a constant operand.
template <std::size_t... Rows>
inline void zeroacc_rows(std::index_sequence<Rows...>)
{
    (hal::tensix_registers::Dst.mark_invalid<hal::tensix_registers::DstMarkInvalid {
         .scope            = hal::tensix_registers::ZeroScope::SingleRow,
         .index            = Rows,
         .width            = hal::tensix_registers::DestWidth::Bits16,
         .address_modifier = hal::AddressModifier::AddrMod1}>(),
     ...);
}
} // namespace detail

/**
 * @brief Clear one 16-row DEST face using ZEROACC's one-row mode.
 *
 * Rows are spelled out at compile time (an index-sequence fold) instead of looped because each ZEROACC's row operand
 * must constant-fold; a loop would only assemble when the unroll hint is honoured, making legality depend on the
 * optimiser.
 * See tenstorrent/tt-metal#67150.
 */
inline void zeroacc_face_by_row()
{
    detail::zeroacc_rows(std::make_index_sequence<16> {});
}

// Replay slots holding one face's dest-to-source move: its STALLWAIT and four MOVD2A/MOVD2B. The math thread's slots
// below replay_buf_offset belong to SFPU ops, so the FPU's recordings start there.
inline constexpr hal::replay::BufferRange REUSE_DEST_MOVE_REPLAY {ckernel::math::replay_buf_offset /*start*/, 5 /*count*/};

/**
 * @brief Configure MOP for eltwise binary operations with dest reuse.
 *
 * ELWADD/ELWSUB: the face's dest-to-source move is recorded in the replay buffer and is the MOP's start op, so one MOP
 * covers every face (a row of faces for COL broadcast). A REPLAY inside the MOP also hides the MOP expander's one-cycle
 * penalty after a MOP that is not followed by another MOP (MOPExpander.md).
 * ELWMUL: MOP outer loop = 1 face, called once per face with the move and ZEROACC between calls, because dest must be
 * cleared before each face computation.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <DEST_TO_SRCA/DEST_TO_SRCB>
 * @param acc_to_dest: Accumulate result to destination register
 * @param tensor_shape: Tensor shape describing tile dimensions
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, MathFidelity math_fidelity, EltwiseBinaryReuseDestType binary_reuse_dest>
inline void eltwise_binary_configure_mop_with_dest_reuse(const std::uint32_t acc_to_dest, const ckernel::TensorShape tensor_shape)
{
    static_assert(
        math_fidelity == MathFidelity::LoFi || eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise multiply");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("eltwise_binary_configure_mop_with_dest_reuse", tensor_shape);

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        hal::replay::record<REUSE_DEST_MOVE_REPLAY>([] { eltwise_binary_reuse_dest_as_src<binary_reuse_dest>(); });
        const std::uint32_t outerloop = (bcast_type == BroadcastType::COL) ? tensor_shape.num_faces_c_dim : tensor_shape.total_num_faces();
        detail::program_eltwise_binary_mop<eltwise_binary_type, bcast_type, math_fidelity>(
            outerloop, acc_to_dest, tensor_shape, hal::replay::get_operation<REUSE_DEST_MOVE_REPLAY>());
    }
    else
    {
        constexpr std::uint32_t outerloop = 1;
        detail::program_eltwise_binary_mop<eltwise_binary_type, bcast_type, math_fidelity>(outerloop, acc_to_dest, tensor_shape);
    }
}

/**
 * @brief Initialize FPU for elementwise binary operations with dest reuse.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <DEST_TO_SRCA/DEST_TO_SRCB> (NONE is rejected)
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param acc_to_dest: Accumulate result to destination register
 * @note @ref _llk_math_eltwise_binary_with_dest_reuse_ runs the configured op with matching template args.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    MathFidelity math_fidelity                   = MathFidelity::LoFi,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::DEST_TO_SRCA>
inline void _llk_math_eltwise_binary_with_dest_reuse_init_(const ckernel::TensorShape tensor_shape, const std::uint32_t acc_to_dest)
{
    static_assert(binary_reuse_dest != EltwiseBinaryReuseDestType::NONE, "Use _llk_math_eltwise_binary_standard_init_ for no dest reuse");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_with_dest_reuse_init_", tensor_shape);

    eltwise_binary_configure_addrmod<eltwise_binary_type, src_b_bcast_type, math_fidelity>();
    eltwise_binary_configure_mop_with_dest_reuse<eltwise_binary_type, src_b_bcast_type, math_fidelity, binary_reuse_dest>(acc_to_dest, tensor_shape);

    enable_src_dvalid_clear();

    reset_counters_abd_f();
}

/**
 * @brief Run the dest-reuse MOP once per face, moving dest into a source register and zeroing the dest face first.
 *
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register (halves tiles per bank and gates the zero-flag clear).
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param loop_count: Number of faces to process.
 * @param face_offset: Index of the first face within the tile.
 * @param clear_fp32_dst_acc: Clear the FP32 dest accumulator face when FP32 mode is enabled.
 * @param dst_index: Tile index into the destination register.
 * @param face_r_dim: Face row dimension; used for HiFi partial-face dest spacing.
 */
template <bool is_fp32_dest_acc_en, EltwiseBinaryReuseDestType binary_reuse_dest, MathFidelity math_fidelity = MathFidelity::LoFi>
inline void eltwise_binary_run_with_dest_reuse(
    const std::uint32_t loop_count,
    const std::uint32_t face_offset,
    const bool clear_fp32_dst_acc,
    const std::uint32_t dst_index,
    const std::uint32_t face_r_dim)
{
    constexpr std::uint32_t ZERO_ACC_MODE = p_zeroacc::CLR_16;
    static_assert(ZERO_ACC_MODE == static_cast<std::uint32_t>(hal::tensix_registers::ZeroScope::Face), "CLR_16 is the Face scope");
    // DEST rows one face spans -- what ZEROACC's 16-row mode clears in a single instruction.
    constexpr std::uint32_t DEST_ROWS_PER_FACE = FACE_R_DIM;
    // DEST rows one tile slot spans. This is DEST geometry, not the tile's logical face count: every tile gets
    // the same slot whatever its shape, because set_dst_write_addr<Tile32x32> places tiles at exactly this stride
    // and the MOP pads partial faces to 16-row spacing (eltwise_binary_configure_mop_with_dest_reuse). A tile with
    // fewer faces uses the low faces of its slot and leaves the rest unused. Derived from the same shift
    // set_dst_write_addr uses so the two cannot drift apart.
    constexpr std::uint32_t DEST_ROWS_PER_TILE = 1u << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    static_assert(DEST_ROWS_PER_TILE == TILE_NUM_FACES * DEST_ROWS_PER_FACE, "DEST slot must hold a full tile");
    static_assert(MAX_TILES_IN_HALF_DEST * DEST_ROWS_PER_TILE == DEST_REGISTER_HALF_SIZE, "DEST slots tile the bank");
    // Rows in one 16-bit DEST bank. The 32-bit bank is half this, but it is excluded below.
    constexpr std::uint32_t DEST_ROWS_PER_BANK = DEST_REGISTER_HALF_SIZE;

#pragma GCC unroll 0
    for (std::uint32_t n = 0; n < loop_count; n++)
    {
        eltwise_binary_reuse_dest_as_src<binary_reuse_dest>();

        // Clear DEST face-by-face when reusing dest as source
        int clear_fp32                     = is_fp32_dest_acc_en && clear_fp32_dst_acc ? 1 : 0;
        const std::uint32_t tiles_per_bank = clear_fp32 ? MAX_TILES_IN_HALF_DEST >> 1 : MAX_TILES_IN_HALF_DEST;
        const std::uint32_t local_tile     = dst_index & (tiles_per_bank - 1);
        const std::uint32_t face_index     = get_dest_index_in_faces(local_tile, face_offset + n);

        // ZEROACC's 16-row mode takes an absolute 16-row block index within the DEST bank, but Blackhole
        // derives that instruction's bank-select from (dest row offset + block index) -- a row offset and a
        // block index added together. Once the sum reaches the bank size the select flips and the clear
        // lands 512 rows away in the other DEST half: the face meant to be cleared keeps the previous
        // accumulation step, and 16 unrelated rows of the other half are zeroed instead. ELWMUL accumulates
        // into DEST, so the stale face surfaces as (previous step + product); ELWADD/ELWSUB overwrite DEST
        // and issue no ZEROACC at all, which is why only ELWMUL shows it.
        //   Measured on p150 with a fixed block index of 31: dest row offset 480 -> clears block 31 (right),
        //   offset 488 or 496 -> clears block 63 (wrong half). At offset 496, indices 0..15 still land
        //   correctly and 16..31 do not -- matching the (offset + index) >= 512 boundary exactly.
        // Here the dest pointer is 64*local_tile + 16*face while the index is 4*local_tile + face, so the
        // sum only reaches 512 on the very last face of the last tile of a 16-bit bank (496 + 31 = 527).
        // A 32-bit bank tops out at 240 + 15 and never trips it. ZEROACC's one-row mode addresses purely
        // in rows (dest offset + RWC + index) and has no such mismatch, so use it for that one face.
        // tt-metal#53693.
        // The fallback is restricted to a 16-bit DEST at compile time. A 32-bit CLR_16 block is not 16
        // consecutive DEST rows, so the row-by-row clear would not be equivalent there -- and a 32-bit
        // bank cannot reach the boundary anyway (its offset tops out at 240 and its index at 15).
        // Note this keys off is_fp32_dest_acc_en, not clear_fp32: with clear_fp32_dst_acc false (the
        // LLK-level default) clear_fp32 is 0 even in FP32 mode, so it says nothing about DEST geometry.
        constexpr bool bank_is_16bit        = !is_fp32_dest_acc_en;
        const std::uint32_t dest_row_offset = (local_tile * DEST_ROWS_PER_TILE) + ((face_offset + n) * DEST_ROWS_PER_FACE);
        const bool crosses_bank             = bank_is_16bit && (dest_row_offset + face_index >= DEST_ROWS_PER_BANK);

        if (crosses_bank)
        {
            zeroacc_face_by_row();
        }
        else
        {
            // The ADDR_MOD applies in Face mode too.
            hal::tensix_registers::Dst.mark_invalid(hal::tensix_registers::DstMarkInvalid {
                .scope            = hal::tensix_registers::ZeroScope::Face,
                .index            = face_index,
                .width            = clear_fp32 ? hal::tensix_registers::DestWidth::Bits32 : hal::tensix_registers::DestWidth::Bits16,
                .address_modifier = hal::AddressModifier::AddrMod1});
        }

        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        if constexpr (is_high_fidelity(math_fidelity))
        {
            if (face_r_dim <= MAX_FPU_ROWS)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::AdvanceAndReset(MAX_FPU_ROWS), .flexible = rwc::Encoding::Incrwc}>();
            }
        }
    }
}

/**
 * @brief Perform elementwise binary operation with dest reuse: Output = SrcA [+, -, *] SrcB, where one src comes from the dest register.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Enable FP32 mode in destination register
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <DEST_TO_SRCA/DEST_TO_SRCB> (NONE is rejected)
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param dst_index: Tile index into the destination register
 * @param clear_fp32_dst_acc: Clears index in destination register when float32 mode is enabled
 * @note Call @ref _llk_math_eltwise_binary_with_dest_reuse_init_ with matching template args before this function.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    EltwiseBinaryReuseDestType binary_reuse_dest>
inline void _llk_math_eltwise_binary_with_dest_reuse_(const ckernel::TensorShape tensor_shape, std::uint32_t dst_index, const bool clear_fp32_dst_acc)
{
    const std::uint32_t num_faces       = tensor_shape.total_num_faces();
    const std::uint32_t num_faces_r_dim = tensor_shape.num_faces_r_dim;
    const std::uint32_t num_faces_c_dim = tensor_shape.num_faces_c_dim;

    static_assert(binary_reuse_dest != EltwiseBinaryReuseDestType::NONE, "Use _llk_math_eltwise_binary_standard_ for no dest reuse");
    static_assert(
        math_fidelity == MathFidelity::LoFi || eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise multiply");
    static_assert(
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
            (eltwise_binary_type == EltwiseBinaryType::ELWMUL),
        "eltwise_binary_type must be ELWADD, ELWSUB, or ELWMUL");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_with_dest_reuse_", tensor_shape);

    // Dest counter always jumps by 32x32 tile spacing regardless of actual tile size
    set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // COL broadcast with dest reuse: the MOP moves and processes one row of faces, then CLR_B
#pragma GCC unroll 0
            for (std::uint32_t face_row = 0; face_row < num_faces_r_dim; face_row++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                rwc::set<rwc::MathCounter {.flip = rwc::Src::B}>();
            }
        }
        else
        {
            // NONE/ROW/SCALAR: the MOP moves and processes every face
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
            }
        }
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // COL broadcast with dest reuse and multiply: process num_faces_c_dim faces per row with ZEROACC
#pragma GCC unroll 0
            for (std::uint32_t face_row = 0; face_row < num_faces_r_dim; face_row++)
            {
                // face_offset = face_row * num_faces_c_dim (position in face array)
                const std::uint32_t face_offset = face_row * num_faces_c_dim;
                eltwise_binary_run_with_dest_reuse<is_fp32_dest_acc_en, binary_reuse_dest, math_fidelity>(
                    num_faces_c_dim, face_offset, clear_fp32_dst_acc, dst_index, tensor_shape.face_r_dim);
                rwc::set<rwc::MathCounter {.flip = rwc::Src::B}>();
            }
        }
        else
        {
            // NONE/ROW/SCALAR: process all faces with ZEROACC
            eltwise_binary_run_with_dest_reuse<is_fp32_dest_acc_en, binary_reuse_dest, math_fidelity>(
                num_faces, 0 /*face_offset*/, clear_fp32_dst_acc, dst_index, tensor_shape.face_r_dim);

            if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
            {
                rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
            }
        }
    }
    clear_dst_reg_addr();
}

} // namespace hal_lib

/*************************************************************************
 * Public API
 *************************************************************************/

/**
 * @brief Initialize FPU to perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 *
 * Dispatches to the standard or dest-reuse implementation based on the binary_reuse_dest template parameter.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param acc_to_dest: Accumulate result to destination register instead of overwriting
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_init_ which feeds SrcA/SrcB.
 * @note @ref _llk_math_eltwise_binary_ runs the configured op with matching template args.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    MathFidelity math_fidelity                   = MathFidelity::LoFi,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool is_fp32_dest_acc_en                     = false>
inline void _llk_math_eltwise_binary_init_(const ckernel::TensorShape tensor_shape, const std::uint32_t acc_to_dest)
{
    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        hal_lib::_llk_math_eltwise_binary_standard_init_<eltwise_binary_type, src_b_bcast_type, math_fidelity, is_fp32_dest_acc_en>(tensor_shape, acc_to_dest);
    }
    else
    {
        hal_lib::_llk_math_eltwise_binary_with_dest_reuse_init_<eltwise_binary_type, src_b_bcast_type, math_fidelity, binary_reuse_dest>(
            tensor_shape, acc_to_dest);
    }

    // ELWADD/ELWMUL/ELWSUB read the Src zero-substitution flag but
    // eltwise-binary init never sets it, so re-establish the operand-driven DEFAULT here — otherwise a preceding
    // copy_init/datacopy op that left PRESERVE leaks into the MOP (denormal Src results differ). Also
    // covers bcast add/sub/mul, which route through this init. Mirrors reduce/transpose/datacopy.
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 *
 * Dispatches to the standard or dest-reuse implementation based on the binary_reuse_dest template parameter.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Enable FP32 mode in destination register
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam binary_reuse_dest: Reuse destination as source type, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @param tensor_shape: Tensor shape describing tile dimensions
 * @param dst_index: Tile index into the destination register
 * @param clear_fp32_dst_acc: Clears index in destination register when float32 mode is enabled
 * @note Call @ref _llk_math_eltwise_binary_init_ with matching template args before this
 *       function, and @ref _llk_math_eltwise_binary_uninit_ after it to restore modified state.
 * @note On the unpack thread, @ref _llk_unpack_AB_ must feed the operand tiles into SrcA/SrcB.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity                   = MathFidelity::LoFi,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void _llk_math_eltwise_binary_(const ckernel::TensorShape tensor_shape, std::uint32_t dst_index, const bool clear_fp32_dst_acc = false)
{
    // Zero-flag leak guard. ELWADD/ELWMUL/ELWSUB honor ALU_ACC_CTRL_Zero_Flag_disabled_src; a prior
    // copy_init/datacopy op leaking PRESERVE here changes denormal Src results. eltwise_binary_init
    // must have re-established the format-driven DEFAULT (fires only under LLK asserts).
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "eltwise_binary: Src zero-substitution flag is not in DEFAULT state — a prior op (copy_init/datacopy) leaked "
        "PRESERVE into ELWADD/ELWMUL/ELWSUB without a format-changing reconfig; denormal Src results will differ");

    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        hal_lib::_llk_math_eltwise_binary_standard_<eltwise_binary_type, src_b_bcast_type, Dst, is_fp32_dest_acc_en, math_fidelity>(tensor_shape, dst_index);
    }
    else
    {
        hal_lib::_llk_math_eltwise_binary_with_dest_reuse_<eltwise_binary_type, src_b_bcast_type, Dst, is_fp32_dest_acc_en, math_fidelity, binary_reuse_dest>(
            tensor_shape, dst_index, clear_fp32_dst_acc);
    }
}

/**
 * @brief Uninitialize/cleanup after elementwise binary operations, restoring any modified state to defaults.
 *
 * @note Reverses @ref _llk_math_eltwise_binary_init_; currently a no-op since all state is transient.
 */
inline void _llk_math_eltwise_binary_uninit_()
{
    // No state to restore - all states are transient or default
}
