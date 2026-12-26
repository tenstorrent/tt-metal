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
    static_assert(
        llk_math_detail::always_false_v<SET_DEST_DVALID, DST>,
        "llk_math_set_dvalid belongs to the dest-dvalid sync scheme, should not be mixed with semaphores which are "
        "currently used in tt-metal.");
    _llk_math_set_dvalid_<SET_DEST_DVALID, DST>();
}

/**
 * All the following functions are added to enable Math <-> Pack synchronization
 * on destination register using semaphores.
 *
 * The following functions should be phased out once the dest dvalid scheme is introduced
 */
// TODO: AM; move from semaphores to a per op programmable dest dvalid scheme, issue #37468

/**
 * @brief Waits until destination register space is available.
 * Blocks on the MATH_PACK semaphore until the packer gets the semaphore.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
inline void llk_math_wait_for_dest_available() { _llk_math_wait_for_dest_available_(); }

/**
 * @brief Signals that the current Dest section is done.
 * Posts MATH_PACK so the packer can proceed. In SyncHalf mode, it also switches this thread to the other section.
 * @tparam EN_32BIT_DEST: Set to true for Dest values with 32 bits in Float32 or Int32 format.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
template <bool EN_32BIT_DEST>
inline void llk_math_dest_section_done() {
    _llk_math_dest_section_done_<DST_SYNC_MODE, EN_32BIT_DEST>();
}

/**
 * @brief Initializes synchronization between math and pack for Dest.
 * Waits for previous packs to finish, resets the destination base, and initializes MATH_PACK and the loan semaphores.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
inline void llk_math_pack_sync_init() {
    reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE)[MATH_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
}

namespace llk_pack_untilize_dvalid_detail {
inline bool math_dvalid_active = false;
inline bool math_hold_zero_srcb = false;
}

template <bool unpack_to_dest>
inline void llk_pack_untilize_math_note_hold_zero_srcb(const std::uint32_t operand) {
    const bool use_u2d = unpack_to_dest && operand_fits_unpack_to_dest<false>(get_operand_id(operand));
    if (!use_u2d) {
        llk_pack_untilize_dvalid_detail::math_hold_zero_srcb = true;
    }
}

template <bool unpack_to_dest>
inline void llk_pack_untilize_math_dvalid_enter(const std::uint32_t operand) {
    if (!llk_pack_untilize_dvalid_detail::math_dvalid_active) {
        const bool use_u2d = unpack_to_dest && operand_fits_unpack_to_dest<false>(get_operand_id(operand));
        if (!use_u2d) {
            _llk_math_pack_sync_init_<DST_SYNC_MODE>();
            TTI_CLEARDVALID(0, 0, 0xF, 0xF, 0, 0);
            ckernel::tensix_sync();
            ckernel::set_up_dest_dvalid_per_thread<ckernel::dest_dvalid_client::FPU>(
                {ckernel::dest_dvalid_client::FPU, ckernel::dest_dvalid_client::PACK});
        }
        llk_pack_untilize_dvalid_detail::math_dvalid_active = true;
    }
}

template <bool unpack_to_dest>
inline void llk_pack_untilize_math_dvalid_set(const std::uint32_t operand) {
    const bool use_u2d = unpack_to_dest && operand_fits_unpack_to_dest<false>(get_operand_id(operand));
    if (!use_u2d) {
        _llk_math_set_dvalid_<ckernel::p_cleardvalid::FPU, DST_SYNC_MODE>();
    }
}

inline void llk_pack_untilize_math_dvalid_exit() {
    if (llk_pack_untilize_dvalid_detail::math_hold_zero_srcb) {
        TTI_CLEARDVALID(ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
        llk_pack_untilize_dvalid_detail::math_hold_zero_srcb = false;
    }
    if (llk_pack_untilize_dvalid_detail::math_dvalid_active) {
        while (ckernel::semaphore_read(ckernel::trisc::semaphore::MATH_PACK) == 0) {
        }
        ckernel::trisc::t6_semaphore_get<>(ckernel::trisc::semaphore::MATH_PACK);
        ckernel::tensix_sync();
        reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE)[MATH_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;
        _llk_math_pack_sync_init_<DST_SYNC_MODE>();
        llk_pack_untilize_dvalid_detail::math_dvalid_active = false;
    }
}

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
