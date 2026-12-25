// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "internal/circular_buffer_interface.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "api/debug/waypoint.h"
#include "ckernel_buf_desc.h"
#include "llk_defs.h"
#include "llk_io.h"
#include "llk_operands.h"
#include "llk_sync.h"
#include "llk_dest_borrow.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK UNPACK COMMON
 *************************************************************************/

/**
 * @brief Program the engine's fixed BFD table entry from the operand's
 * DFB info (shape, L1 base, formats). The DFB id is
 * used only to fetch buffer info — it never doubles as the BFD id.
 *
 * @tparam E: fixed BFD id of the UNPACR engine that will consume the descriptor (BFD_ID_UNP0 or BFD_ID_UNP1)
 * @tparam MODE: L1 access mode for the descriptor; Strided collapses y/z dims to 1 for the
 * UNPACR_STRIDE tilize sequences.
 * @param operand_id: Input DFB used to look up the descriptor parameters
 */
template <std::uint8_t E, ckernel::trisc::L1AccessMode MODE = ckernel::trisc::L1AccessMode::Continuous>
inline void llk_unpack_program_bfd(const std::uint32_t operand_id) {
    LLK_REINIT_GUARD_NOTE_PROGRAMMED(E, operand_id);
    // TODO: multi-TC not handled — only tc_slots[0]'s L1 base is programmed. When a DFB is mapped
    // across multiple TCs this must program one descriptor per active tc_slot (same gap in
    // llk_pack_program_bfd). Tied to the DFB<->buffer-descriptor decouple work.
    ckernel::trisc::program_bfd<E, MODE>(
        get_operand_tensor_shape(operand_id),
        dfb_ring_base_addr(get_local_dfb_interface(operand_id)),
        static_cast<std::uint32_t>(unpack_src_format[operand_id]));
}

/**
 * @brief Programs source register format for both UNP_A and UNP_B
 *
 * Buffer descriptors are no longer programmed here: BFD ids are an LLK-internal resource
 * fixed per engine (see ckernel_buf_desc.h) and each op's llk_unpack_*_init
 * programs its own table entry. DFB ids never double as BFD ids.
 *
 * Also resets the unpacker's Dest addressing. Each borrow provides the lender's section base.
 *
 * @param operandA: The input0 operand circular buffer
 * @param operandB: The input1 operand circular buffer
 */
inline void llk_unpack_hw_configure(const std::uint32_t unpA_operand, const std::uint32_t unpB_operand) {
    const std::uint32_t unpA_operand_id = get_operand_id(unpA_operand);
    const std::uint32_t unpB_operand_id = get_operand_id(unpB_operand);

    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        static_cast<DataFormat>(unpack_dst_format[unpA_operand_id]),
        static_cast<DataFormat>(unpack_dst_format[unpB_operand_id]));

    reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE)[UNPACK_TO_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;
    if constexpr (UnpackToDestEn) {
        _llk_unpack_dest_init_();
    }
}

namespace llk_pack_untilize_dvalid_detail {
inline bool unpack_dvalid_active = false;
}

inline void llk_pack_untilize_unpack_dvalid_enter(const std::uint32_t operand) {
    if (!llk_pack_untilize_dvalid_detail::unpack_dvalid_active) {
        if constexpr (UnpackToDestEn) {
            if (operand_fits_unpack_to_dest<false>(get_operand_id(operand))) {
                while (ckernel::semaphore_read(ckernel::trisc::semaphore::MATH_PACK) > 0) {
                }
                _llk_unpack_dest_init_();
                TTI_CLEARDVALID(0, 0, 0xF, 0xF, 0, 0);
                ckernel::tensix_sync();
                ckernel::set_up_dest_dvalid_per_thread<ckernel::dest_dvalid_client::UNPACK>(
                    {ckernel::dest_dvalid_client::UNPACK, ckernel::dest_dvalid_client::PACK});
            }
        }
        llk_pack_untilize_dvalid_detail::unpack_dvalid_active = true;
    }
}

inline void llk_pack_untilize_unpack_dvalid_exit() {
    if (llk_pack_untilize_dvalid_detail::unpack_dvalid_active) {
        while (ckernel::semaphore_read(ckernel::trisc::semaphore::PACK_UNPACK) == 0) {
        }
        ckernel::trisc::t6_semaphore_get<>(ckernel::trisc::semaphore::PACK_UNPACK);
        TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, 0, 0, ckernel::p_stall::UNPACK0);
        ckernel::tensix_sync();
        reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE)[UNPACK_TO_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;
        if constexpr (UnpackToDestEn) {
            _llk_unpack_dest_init_();
        }
        llk_pack_untilize_dvalid_detail::unpack_dvalid_active = false;
    }
}

/**
 * @brief Programs l1 info & source register format for UNP_A
 *
 * @param operandA: The input operand circular buffer
 */
inline void llk_unpack_hw_configure(const std::uint32_t unpA_operand) {
    llk_unpack_hw_configure(unpA_operand, unpA_operand);
}

inline bool should_reconfig_src_reg_df(std::uint32_t old_operand, std::uint32_t new_operand) {
    return (unpack_src_format[old_operand] != unpack_src_format[new_operand]) ||
           (unpack_dst_format[old_operand] != unpack_dst_format[new_operand]);
}

/**
 * Reprograms unpacker THCON OUT_DATA_FORMAT only (gasket); L1 format stays in buffer descriptors.
 */
template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_unpack_reconfig_data_format_srca(const std::uint32_t srca_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    const std::uint32_t srca_operand_id = get_operand_id(srca_new_operand);
    // UnpackToDestEn is kernel-wide. Only an operand unpacked to Dest has a Float32 gasket format (one read through
    // SrcA gets TF32 or narrower), so Float32 marks this operand as a to-Dest one. Int32 keeps an Int32 gasket format
    // on either path, so it cannot tell us; Int32 to-Dest reconfigs are tracked in #67820.
    _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, EN_32BIT_DEST>(
        unpack_src_format[srca_operand_id],
        unpack_dst_format[srca_operand_id],
        UnpackToDestEn && operand_fits_unpack_to_dest(srca_operand_id));
}

template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 /*maybe_unused*/ = false>
inline void llk_unpack_reconfig_data_format_srcb(const std::uint32_t srcb_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    const std::uint32_t srcb_operand_id = get_operand_id(srcb_new_operand);
    _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, EN_32BIT_DEST>(
        unpack_src_format[srcb_operand_id], unpack_dst_format[srcb_operand_id]);
}

template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format_srca(
    const std::uint32_t srca_old_operand, const std::uint32_t srca_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    // Silent no-op if old/new operands already share both src and dst formats.
    if (!should_reconfig_src_reg_df(srca_old_operand, srca_new_operand)) {
        return;
    }
    llk_unpack_reconfig_data_format_srca<EN_32BIT_DEST, dim_stride_target, skip_int8>(srca_new_operand);
}

template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format_srcb(
    const std::uint32_t srcb_old_operand, const std::uint32_t srcb_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    // Silent no-op if old/new operands already share both src and dst formats.
    if (!should_reconfig_src_reg_df(srcb_old_operand, srcb_new_operand)) {
        return;
    }
    llk_unpack_reconfig_data_format_srcb<EN_32BIT_DEST, dim_stride_target, skip_int8>(srcb_new_operand);
}

template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format(
    const std::uint32_t srca_new_operand, const std::uint32_t srcb_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    llk_unpack_reconfig_data_format_srca<EN_32BIT_DEST, dim_stride_target, skip_int8>(srca_new_operand);
    llk_unpack_reconfig_data_format_srcb<EN_32BIT_DEST, dim_stride_target, skip_int8>(srcb_new_operand);
}

template <bool EN_32BIT_DEST, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format(
    const std::uint32_t srca_old_operand,
    const std::uint32_t srca_new_operand,
    const std::uint32_t srcb_old_operand,
    const std::uint32_t srcb_new_operand) {
    static_assert(
        dim_stride_target == p_dim_stride_target::IGNORE,
        "Quasar unpack reconfig does not support stride/tile-dimension changes");
    llk_unpack_reconfig_data_format_srca<EN_32BIT_DEST, dim_stride_target, skip_int8>(
        srca_old_operand, srca_new_operand);
    llk_unpack_reconfig_data_format_srcb<EN_32BIT_DEST, dim_stride_target, skip_int8>(
        srcb_old_operand, srcb_new_operand);
}

/**
 * @brief In a kernel that unpacks to a 32-bit Dest, set unpacker 1 to the format of the operand it reads.
 *
 * In such a kernel, a SrcA-route init sets unpacker 1 to its own operand's format (its datacopy retags SrcB through
 * unpacker 1). SrcB reconfig tracking does not see that write, so each init that unpacks an operand into SrcB sets
 * unpacker 1 back to that operand's format. A 32-bit table format is not written, because SrcB does not take it.
 *
 * @param operand_id: Operand id (not the DFB id) of the operand that unpacker 1 reads
 */
inline void llk_unpack_set_unp1_format(const std::uint32_t operand_id) {
    if constexpr (DST_ACCUM_MODE && UnpackToDestEn) {
        const auto fmt = static_cast<DataFormat>(unpack_dst_format[operand_id]);
        if (fmt != DataFormat::Float32 && fmt != DataFormat::Int32) {
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, DST_ACCUM_MODE>(
                unpack_src_format[operand_id], unpack_dst_format[operand_id]);
        }
    }
}

/**
 * @brief Issues a dummy SrcB dvalid so the math thread can satisfy its SRCB_VLD stall in transpose-dest and in
 * broadcast from DEST. Issued in program order, inside the Dest loan when called between borrow and return.
 */
inline void llk_unpack_set_srcb_dummy_valid() { _llk_unpack_set_srcB_dummy_valid_(); }
