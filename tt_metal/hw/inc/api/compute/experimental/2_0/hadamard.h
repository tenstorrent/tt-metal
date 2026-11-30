// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/experimental/hadamard.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "data_format_derive.h"
#include "experimental/2_0/llk_hw_configure.h"
#include "sanitizer/api.h"

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_hadamard.h"
#endif

// LLKOperand overloads live in this opt-in header, like 2_0/custom_mm.h:
// pulling ckernel::experimental into legacy kernels can collide with the
// top-level experimental namespace used by kernel_args.h.
//
// The input stays a CB and H_16 is an LLKOperand, otherwise the contracts of
// hadamard.h apply. The H_16 address is in 16-byte words, using the same base
// convention as cb_read_address(). The caller owns H_16's readiness, and H_16
// must stay at the address the init programmed while transforms run.

namespace ckernel {

template <bool normalize = true, bool fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat FH, TensorShape SH>
ALWI void hadamard_h128_init(
    const std::uint32_t in_cb_id, experimental::LLKOperand<FH, SH> h16, const std::uint32_t out_cb_id) {
    SAN_HOOK(unsupported());
    static_assert(!(normalize && fp32_dest_acc_en), "hadamard_h128 normalize=true is not supported with fp32 dest");
    // Referenced only inside UNPACK/MATH, so PACK would otherwise warn -Wunused-but-set-variable.
    [[maybe_unused]] constexpr auto h16_descriptor = experimental::LLKOperand<FH, SH>::descriptor;

    UNPACK((llk_unpack_hw_configure<fp32_dest_acc_en, h16_descriptor, h16_descriptor>()));
    UNPACK(({
        LLK_ASSERT(
            get_operand_src_format(get_operand_id(in_cb_id)) == static_cast<std::uint32_t>(FH),
            "Hadamard H128 unpack requires the input format to match h16");
        llk_unpack_hadamard_h128_init<h16_descriptor>(h16.l1_address);
    }));

    MATH((llk_math_pack_sync_init<fp32_dest_acc_en>()));
    MATH((llk_math_hw_configure<fp32_dest_acc_en, h16_descriptor, h16_descriptor>()));
    MATH((llk_math_hadamard_h128_init<MATH_FIDELITY, normalize>()));

    PACK((llk_pack_hw_configure<fp32_dest_acc_en>(out_cb_id)));
    PACK((llk_pack_init<ckernel::PackMode::Default>(out_cb_id)));
    PACK((llk_pack_dest_init<fp32_dest_acc_en, ckernel::PackMode::Default>(out_cb_id)));
}

template <bool normalize = true, bool fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat FH, TensorShape SH>
ALWI void hadamard_h128_init_short(
    const std::uint32_t in_cb_id, experimental::LLKOperand<FH, SH> h16, const std::uint32_t out_cb_id) {
    SAN_HOOK(unsupported());
    static_assert(!(normalize && fp32_dest_acc_en), "hadamard_h128 normalize=true is not supported with fp32 dest");
    [[maybe_unused]] constexpr auto h16_descriptor = experimental::LLKOperand<FH, SH>::descriptor;
    [[maybe_unused]] constexpr auto h16_register_format =
        static_cast<std::uint32_t>(infer_unpack_dst_format(FH, fp32_dest_acc_en));
    [[maybe_unused]] constexpr std::uint32_t h16_tile_size = experimental::tile_stride_words(FH, SH);

    // The CB API's reconfig_full_operand(h16, h16): both sources take h16's format and geometry.
    UNPACK((_llk_unpack_reconfig_data_format_srca_impl_<fp32_dest_acc_en, p_dim_stride_target::FACE_ROW_MAJOR, false>(
        static_cast<std::uint32_t>(FH), h16_register_format, h16_tile_size, SH.face_r_dim, SH.total_num_faces())));
    UNPACK((_llk_unpack_reconfig_data_format_srcb_impl_<fp32_dest_acc_en, p_dim_stride_target::FACE_ROW_MAJOR, false>(
        static_cast<std::uint32_t>(FH), h16_register_format, h16_tile_size, SH.face_r_dim, SH.total_num_faces())));
    MATH((_llk_math_reconfig_data_format_<fp32_dest_acc_en, false>(h16_register_format, h16_register_format)));

    UNPACK(({
        LLK_ASSERT(
            get_operand_src_format(get_operand_id(in_cb_id)) == static_cast<std::uint32_t>(FH),
            "Hadamard H128 unpack requires the input format to match h16");
        llk_unpack_hadamard_h128_init<h16_descriptor>(h16.l1_address);
    }));
    MATH((llk_math_hadamard_h128_init<MATH_FIDELITY, normalize>()));
    pack_reconfig_data_format<true, fp32_dest_acc_en>(out_cb_id);
}

template <bool normalize = true, DataFormat FH, TensorShape SH>
ALWI void hadamard_h128_tile(
    const std::uint32_t in_cb_id,
    experimental::LLKOperand<FH, SH> h16,
    const std::uint32_t in_tile_index,
    const std::uint32_t h16_tile_index,
    const std::uint32_t dst_index) {
    SAN_HOOK(unsupported());
    UNPACK(({
        const auto in_id = get_operand_id(in_cb_id);
        const auto& in = get_local_cb_interface(in_id);
        LLK_ASSERT(
            in.fifo_rd_ptr + in.fifo_page_size * in_tile_index +
                    (SCALE_DATUM_SIZE(get_operand_src_format(in_id), HADAMARD_H128_INPUT_DATUMS) >> cb_addr_shift) <=
                in.fifo_limit,
            "Hadamard H128 input read exceeds CB boundary");
        llk_unpack_hadamard_h128<experimental::LLKOperand<FH, SH>::descriptor>(
            experimental::detail::tile_address(h16, h16_tile_index),
            in.fifo_rd_ptr - 1 + in.fifo_page_size * in_tile_index);
    }));
    MATH((llk_math_hadamard_h128<MATH_FIDELITY, normalize>(dst_index)));
}

}  // namespace ckernel
