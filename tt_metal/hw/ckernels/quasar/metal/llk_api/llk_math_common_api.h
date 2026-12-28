// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_io.h"
#include "llk_math_common.h"
#include "llk_operands.h"
#include "llk_sync.h"
#include "api/debug/waypoint.h"

namespace llk_math_detail {
template <auto...>
inline constexpr bool always_false_v = false;
}  // namespace llk_math_detail

/*************************************************************************
 * LLK MATH COMMON
 *************************************************************************/

/**
 *
 * @brief Configures math hardware.
 * Sets up ALU formats for math destination register and source registers.
 *
 * @tparam EN_32BIT_DEST_FORMAT: Set to true to use 32bit math dest in Float32 or Int32 format
 * @param srca_operand: The srcA input operand circular buffer, used to infer the srcA data_format
 * @param srcb_operand: The srcB input operand circular buffer, used to infer the srcB data_format
 */
template <bool EN_32BIT_DEST_FORMAT>
inline void llk_math_hw_configure(const std::uint32_t srca_operand, const std::uint32_t srcb_operand) {
    const std::uint32_t srca_operand_id = get_operand_id(srca_operand);
    const std::uint32_t srcb_operand_id = get_operand_id(srcb_operand);

    const DataFormat srca_format = static_cast<DataFormat>(unpack_dst_format[srca_operand_id]);
    const DataFormat srcb_format = static_cast<DataFormat>(unpack_dst_format[srcb_operand_id]);

    _llk_math_srcAB_hw_configure_<EN_32BIT_DEST_FORMAT>(srca_format, srcb_format);
}

inline void llk_math_reconfig_remap(const bool /*remap_enable*/) {}

/**
 * @brief Returns the effective math fidelity for an eltwise binary operation.
 * Math fidelity only applies to ELWMUL; for all other binary ops (ELWADD/ELWSUB), LoFi is used.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam math_fidelity: The requested math fidelity
 * @return The requested math_fidelity for ELWMUL, MathFidelity::LoFi otherwise.
 */
template <EltwiseBinaryType eltwise_binary_type, MathFidelity math_fidelity>
inline constexpr MathFidelity get_effective_math_fidelity() {
    return (eltwise_binary_type == EltwiseBinaryType::ELWMUL) ? math_fidelity : MathFidelity::LoFi;
}

/**
 * @brief Sets the dest dvalid for FPU/SFPU
 *
 * @tparam SET_DEST_DVALID: which client to set data valid for, values = p_cleardvalid::FPU/SFPU
 * @tparam DST: Destination register banking mode: SyncHalf = double banked (math/pack overlap), SyncFull = one bank
 *(serialized)
 *
 * @warning SYNC SCHEME: dest-dvalid. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 **/
template <std::uint8_t SET_DEST_DVALID, DstSync DST>
inline void llk_math_set_dvalid() {
    _llk_math_set_dvalid_<SET_DEST_DVALID, DST>();
}

/**
 * @brief Dest availability wait for math (no-op under hardware dest-dvalid).
 *
 * FPU, SFPU, and UNPACK_TO_DEST instructions hardware-stall on dest_dvalid bit 0 == 0
 * until the packer releases the target bank.
 */
inline __attribute__((noinline)) void llk_math_wait_for_dest_available() {
    // Compiler barrier matching the former semaphore wait so GCC does not carry SFPU LREG state across tile_regs_acquire().
    asm volatile("" ::: "memory");
}

/**
 * @brief Signals that the current Dest section is done via hardware dest-dvalid.
 * @tparam EN_32BIT_DEST: Set to true for Dest values with 32 bits in Float32 or Int32 format.
 */
template <bool EN_32BIT_DEST>
inline void llk_math_dest_section_done() {
    _llk_math_dest_dvalid_section_done_<DST_SYNC_MODE, EN_32BIT_DEST>();
}

/**
 * @brief Initializes hardware dest-dvalid synchronization between math, SFPU, unpack-to-dest, and pack.
 */
inline void llk_math_pack_sync_init() { _llk_math_dest_dvalid_sync_init_<DST_SYNC_MODE>(); }

// Math has no per-tile data-format state on Quasar; format reconfig is unpack-only.
// The wrappers below are intentionally empty no-ops, kept so reconfig_data_format.h
// can issue MATH((...)) uniformly across arches.
template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format_srca(const std::uint32_t /*srca_new_operand*/) {}

template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format_srcb(const std::uint32_t /*srcb_new_operand*/) {}

template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format(
    const std::uint32_t /*srca_new_operand*/, const std::uint32_t /*srcb_new_operand*/) {}

template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format(
    const std::uint32_t /*srca_old_operand*/,
    const std::uint32_t /*srca_new_operand*/,
    const std::uint32_t /*srcb_old_operand*/,
    const std::uint32_t /*srcb_new_operand*/) {}

template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format_srca(
    const std::uint32_t /*srca_old_operand*/, const std::uint32_t /*srca_new_operand*/) {}

template <bool EN_32BIT_DEST /*maybe_unused*/, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_math_reconfig_data_format_srcb(
    const std::uint32_t /*srcb_old_operand*/, const std::uint32_t /*srcb_new_operand*/) {}
