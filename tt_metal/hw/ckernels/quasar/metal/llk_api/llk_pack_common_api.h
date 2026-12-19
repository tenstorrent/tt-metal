// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ckernel.h"
#include "ckernel_buf_desc.h"
#include "llk_outputs.h"
#include "llk_pack_common.h"
#include "llk_sync.h"
#include "llk_defs.h"
#include "api/dataflow/dataflow_buffer.h"

namespace llk_pack_detail {
template <auto...>
inline constexpr bool always_false_v = false;
}  // namespace llk_pack_detail

/*************************************************************************
 * LLK PACK COMMON
 *************************************************************************/

/**
 * @brief Program the Pack0 BFD table entry from the output's
 * DFB info (shape, L1 base, formats). The DFB
 * id is used only to fetch buffer info — it never doubles as the BFD id.
 *
 * @tparam MODE: L1 access mode for the descriptor; Strided collapses y/z dims to 1 for the
 * PACR_STRIDE untilize sequences.
 * @param output_id: Output DFB used to look up the descriptor parameters
 */
template <ckernel::trisc::L1AccessMode MODE = ckernel::trisc::L1AccessMode::Continuous>
inline void llk_pack_program_bfd(const std::uint32_t output_id) {
    LLK_REINIT_GUARD_NOTE_PROGRAMMED(ckernel::trisc::BFD_ID_PACK0, output_id);
    // TODO: multi-TC not handled — only tc_slots[0]'s L1 base is programmed. When a DFB is mapped
    // across multiple TCs this must program one descriptor per active tc_slot (same gap in
    // llk_unpack_program_bfd). Tied to the DFB<->buffer-descriptor decouple work.
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, MODE>(
        get_output_tensor_shape(output_id),
        get_local_dfb_interface(output_id).tc_slots[0].base_addr,
        static_cast<std::uint32_t>(pack_dst_format[output_id]));
}

/**
 * @brief Programs packer0 math destination register format
 *
 * Buffer descriptors are no longer programmed here: BFD ids are an LLK-internal resource
 * fixed per engine (see ckernel_buf_desc.h) and each op's llk_pack_*_init
 * programs its own table entry. DFB ids never double as BFD ids.
 *
 * @tparam EN_32BIT_DEST: Set to true to use 32bit Destination register mode
 * @param pack_output The output DataFlow Buffer identifier
 */
template <bool EN_32BIT_DEST>
inline void llk_pack_hw_configure(const std::uint32_t pack_output) {
    const std::uint32_t output_id = get_output_id(pack_output);

    _llk_pack_hw_configure_<p_pacr::PACK0, EN_32BIT_DEST>(
        static_cast<DataFormat>(pack_src_format[output_id]), ckernel::ReluConfig::none());
}

inline bool should_reconfig_pack_in_data_format(const std::uint32_t old_output, const std::uint32_t new_output) {
    const std::uint32_t old_output_id = get_output_id(old_output);
    const std::uint32_t new_output_id = get_output_id(new_output);
    return (pack_src_format[old_output_id] != pack_src_format[new_output_id]) ||
           (pack_dst_format[old_output_id] != pack_dst_format[new_output_id]);
}

/**
 * Forget the live pack output (Blackhole's constant-output reconfigure skips a live one; here every reconfigure writes). A no op.
 */
inline void llk_pack_live_forget() {}

/**
 * Reprograms packer THCON IN_DATA_FORMAT only (gasket); L1 format stays in buffer descriptors.
 */
template <bool EN_32BIT_DEST /*maybe_unused*/>
inline void llk_pack_reconfig_data_format(const std::uint32_t new_output) {
    const std::uint32_t output_id = get_output_id(new_output);
    _llk_pack_reconfig_data_format_<p_pacr::PACK0>(pack_src_format[output_id], pack_dst_format[output_id]);
}

template <bool EN_32BIT_DEST>
inline void llk_pack_reconfig_data_format(const std::uint32_t old_output, const std::uint32_t new_output) {
    if (!should_reconfig_pack_in_data_format(old_output, new_output)) {
        return;
    }
    llk_pack_reconfig_data_format<EN_32BIT_DEST>(new_output);
}

/**
 * llk_pack_reconfig_data_format for an output known at compile time (the constant call sites of pack_reconfig_data_format):
 * here the same reconfigure as with the output at run time.
 */
template <bool EN_32BIT_DEST, std::uint32_t new_output>
inline void llk_pack_reconfig_data_format_ct() {
    llk_pack_reconfig_data_format<EN_32BIT_DEST>(new_output);
}

/**
 * llk_pack_reconfig_data_format(old_output, new_output) for a new output known at compile time: here the same call as with
 * both outputs at run time. The first form takes old_output at run time, the second at compile time.
 */
template <bool EN_32BIT_DEST, std::uint32_t new_output>
inline void llk_pack_reconfig_data_format_ct2(const std::uint32_t old_output) {
    llk_pack_reconfig_data_format<EN_32BIT_DEST>(old_output, new_output);
}

template <bool EN_32BIT_DEST, std::uint32_t old_output, std::uint32_t new_output>
inline void llk_pack_reconfig_data_format_ct2() {
    llk_pack_reconfig_data_format<EN_32BIT_DEST>(old_output, new_output);
}

/**
 * @brief Clears the data valid for destination register after Packer 0 is done packing
 * and zeroes out the dest bank(s) used by packer 0
 *
 * @tparam DST: Destination register banking mode: SyncHalf = double banked (math/pack overlap), SyncFull = one bank
 *(serialized)
 * @tparam EN_32BIT_DEST: flag to show if Destination register is set to 32-bit mode
 *
 * @warning SYNC SCHEME: dest-dvalid. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 **/
template <DstSync DST, bool EN_32BIT_DEST>
inline void llk_pack_dest_dvalid_section_done() {
    static_assert(
        llk_pack_detail::always_false_v<DST, EN_32BIT_DEST>,
        "llk_pack_dest_dvalid_section_done belongs to the dest-dvalid sync scheme, should not be mixed with "
        "semaphores which are currently used in tt-metal.");
    _llk_pack_dest_dvalid_section_done_<DST, EN_32BIT_DEST>();
}

/**
 * All the following functions are added to enable Math <-> Pack synchronization
 * on the destination register using semaphores.
 *
 * The following functions should be phased out once the dest dvalid scheme is introduced
 */
// TODO: AM; move from semaphores to a per op programmable dest dvalid scheme, issue #37468

/**
 * @brief Waits until math has finished producing data for the current Destination Register section.
 * Blocks on the math–pack semaphore so the packer does not read dest before math has written it.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
inline void llk_packer_wait_for_math_done() { _llk_packer_wait_for_math_done_(); }

/**
 * @brief Releases the current Dest section after the packer has finished reading it.
 * Clears the used Dest banks, then decrements MATH_PACK so math can use the section again. Unpack-to-dest takes the
 * same path: UNPACK writes Dest only under a loan from a section owner, which comes after this release.
 *
 * @tparam EN_32BIT_DEST True if the math destination uses 32 bits per value, false if it uses 16 bits.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
template <bool EN_32BIT_DEST>
inline void llk_pack_dest_section_done() {
    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, DST_SYNC_MODE, EN_32BIT_DEST>();
}

/**
 * @brief Reset packer dest-bank parity to bank 0 at program start (pack-side mirror of llk_math_pack_sync_init and of
 * the unpack-side reset in llk_unpack_hw_configure).
 *
 * In both paths PACR addresses DEST via THCON_PACKER0_REG0_SRC_ADDR_OFFSET plus its tile counter, and
 * llk_pack_dest_section_done moves that offset per section in SyncHalf. The bank-0 offset is established here, once per
 * program, and not in the per-op llk_pack_init: op inits may run inside a tile loop, and a reset there would desync
 * pack from unpack.
 *
 * @warning SYNC SCHEME: semaphores. There are two mutually exclusive Dest register synchronization schemes: the
 * dest-dvalid scheme and the semaphore scheme. Never mix them. Currently the semaphore scheme is used in llk and
 * compute APIs.
 */
inline void llk_pack_dest_init() {
    // Zeroes the bank offset and writes it to the packer in both sync modes, so a SyncFull program never inherits a
    // SyncHalf predecessor's bank.
    _llk_pack_dest_init_<p_pacr::PACK0, DST_SYNC_MODE>();
}

/**
 * @brief Configure packer ReLU at runtime from a packed uint32.
 * @param config Packed uint32: bits [1:0] = ReluType, bits [31:16] = threshold.
 * @note DST_ACCUM_MODE stands for a 32-bit pack src: true for every float output except Fp8_e4m3 (16-bit pack src).
 */
TT_ALWAYS_INLINE void llk_pack_relu_config(const std::uint32_t config) {
    _llk_pack_relu_config_<p_pacr::PACK0, DST_ACCUM_MODE>(ckernel::ReluConfig::from_packed(config));
}

TT_ALWAYS_INLINE void llk_pack_relu_config(const ckernel::ReluConfig& relu_config) {
    _llk_pack_relu_config_<p_pacr::PACK0, DST_ACCUM_MODE>(relu_config);
}

/**
 * @brief: Configure packer0 to enable or disable l1 accumulation
 * @param l1_acc_en: if false -> l1 acc is disabled, true -> l1 acc enabled
 **/
inline void llk_pack_reconfig_l1_acc(const std::uint32_t l1_acc_en) { _llk_pack_set_l1_acc_<p_pacr::PACK0>(l1_acc_en); }
