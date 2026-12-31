// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_unpack_A_api.h"  // legacy CB-id API + the unified llk_unpack_A_init_impl / llk_unpack_A_impl
#include "data_format_derive.h"
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "experimental/2_0/llk_formats.h"  // tile_stride_words
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK A -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API (llk_unpack_A_init / llk_unpack_A), distinguished by taking an
 * LLKMemDescriptor as the first NTTP instead of a CB id. DESC carries the buffer L1 format + geometry
 * (folds -> DCE); the SrcA register format is derived HERE from DESC.format + the fp32-dest-acc flag
 * (data_format_derive.h) and never exposed above the LLK. Both overloads forward to the same unified
 * cores as the CB-id API. The runtime base pointer comes from the caller via cb_operand_helpers.h::cb_read_address.
 *
 * A Float32 buffer at a 32-bit Dest has two register formats: Float32 when it is unpacked straight to Dest, Tf32 when
 * it goes into a Src register. compute_kernel_hw_startup and reconfig_data_format_srca/srcb program the Src one, as
 * the legacy host does by default. Only the unpack-to-Dest init moves unpacker A to Float32, so every init that
 * unpacks such an operand through unpacker A programs the format of its own path (llk_unpack_float32_format_srca).
 *************************************************************************/

/**
 * @brief Register format of operand DESC on unpacker A for the given path.
 *
 * @tparam DESC: The operand's L1 descriptor (format and tile shape).
 * @tparam is_fp32_dest_acc_en: Whether Dest is 32-bit.
 * @tparam unpack_to_dest: true for the unpack-to-Dest path, false for an unpack into a Src register.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en, bool unpack_to_dest>
constexpr std::uint8_t llk_unpack_A_reg_fmt = static_cast<std::uint8_t>(
    unpack_to_dest ? ckernel::infer_unpack_dst_format(DESC.format, is_fp32_dest_acc_en)
                   : ckernel::infer_unpack_src_format(DESC.format, is_fp32_dest_acc_en));

/**
 * @brief Program unpacker A with register format RegFmt for a Float32 operand at a 32-bit Dest.
 *
 * Called by the inits that unpack DESC through unpacker A. Compiles to nothing for any other format or Dest width:
 * there the register format does not depend on the path, and startup / reconfig have already programmed it.
 * Uses the SrcA format reconfig of the legacy API, so the operand's L1 format and tile size are programmed too.
 *
 * @tparam DESC: The operand unpacker A reads (format and tile shape).
 * @tparam is_fp32_dest_acc_en: Whether Dest is 32-bit.
 * @tparam RegFmt: The register format of the caller's path: Float32 for unpack-to-Dest, the Src format otherwise.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en, std::uint8_t RegFmt>
inline void llk_unpack_float32_format_srca() {
    if constexpr (DESC.format == DataFormat::Float32 && is_fp32_dest_acc_en) {
        _llk_unpack_reconfig_data_format_srca_impl_<
            is_fp32_dest_acc_en,
            p_dim_stride_target::IGNORE,
            true /*skip_int8*/>(
            static_cast<std::uint32_t>(DESC.format),
            RegFmt,
            ckernel::experimental::tile_stride_words(DESC.format, DESC.shape),
            DESC.shape);
    }
}

/**
 * @brief Two-operand form of @ref llk_unpack_float32_format_srca: program unpacker A for a Float32 operand A at a
 * 32-bit Dest, with the Src register format the pair (A, B) unpacks to.
 *
 * Called by the two-operand inits (eltwise binary, matmul). Compiles to nothing when operand A is not Float32.
 *
 * @tparam DESC_A: The operand unpacker A reads (format and tile shape).
 * @tparam DESC_B: The operand unpacker B reads; only its format is used, to pick the pair's Src format.
 */
template <ckernel::experimental::LLKMemDescriptor DESC_A, ckernel::experimental::LLKMemDescriptor DESC_B>
inline void llk_unpack_AB_float32_format_srca() {
    if constexpr (DESC_A.format == DataFormat::Float32) {
        constexpr DataFormat A = DESC_A.format;
        constexpr DataFormat B = DESC_B.format;
        llk_unpack_float32_format_srca<
            DESC_A,
            DST_ACCUM_MODE,
            static_cast<std::uint8_t>(ckernel::infer_unpack_dst_format_2op<A, B>(DST_ACCUM_MODE))>();
    }
}

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A_init(
    const std::uint32_t transpose_of_faces = 0,
    const std::uint32_t within_face_16x16_transpose = 0,
    [[maybe_unused]] const std::uint32_t l1_base = 0) {  // Quasar's buffer-descriptor base; unused here
    constexpr std::uint8_t RegFmt = llk_unpack_A_reg_fmt<DESC, is_fp32_dest_acc_en, unpack_to_dest>;
    // Dest reuse as SrcA and the broadcasts read the operand through unpacker B, which no init reprograms.
    if constexpr (_llk_unpack_A_address_on_unpacker_A_<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>()) {
        llk_unpack_float32_format_srca<DESC, is_fp32_dest_acc_en, RegFmt>();
    }
    llk_unpack_A_init_impl<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>(
        transpose_of_faces, within_face_16x16_transpose, DESC.shape, static_cast<std::uint32_t>(DESC.format), RegFmt);
}

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A(
    std::uint32_t base_ptr, [[maybe_unused]] std::uint32_t dst_index = 0) {  // Quasar's to-Dest tile; unused here

    SAN_HOOK(unsupported());
    constexpr std::uint8_t RegFmt = llk_unpack_A_reg_fmt<DESC, is_fp32_dest_acc_en, unpack_to_dest>;
    llk_unpack_A_impl<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>(
        base_ptr, static_cast<std::uint32_t>(DESC.format), RegFmt);
}

// Unpack straight to Dest (same names as Quasar). The BH LLK takes this route only for a 32-bit input; the math side
// pairs it with llk_math_unpack_to_dest (the BH unpack-to-Dest handshake).
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_A_to_dest_init([[maybe_unused]] const std::uint32_t l1_base = 0) {
    llk_unpack_A_init<DESC, is_fp32_dest_acc_en, BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>();
}

template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_A_to_dest(std::uint32_t base_ptr, [[maybe_unused]] std::uint32_t dst_index) {
    llk_unpack_A<DESC, is_fp32_dest_acc_en, BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        base_ptr);
}

/** @brief No-op unpack. Blackhole needs no unpacker op between a wait and a pop, so this emits nothing. */
inline void llk_unpack_nop([[maybe_unused]] const std::uint32_t bd_base) {}
