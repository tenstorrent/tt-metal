// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// These wrappers are intended exclusively for LLK tests and are only available
// when the LLK infrastructure is enabled.
#ifdef ENV_LLK_INFRA

#include <cstdint>

#include "experimental/llk_math_eltwise_binary_custom.h"
#include "experimental/llk_math_matmul_custom_no_mop.h"
#include "experimental/llk_math_reduce_custom.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_reduce.h"
#include "llk_math_transpose_dest.h"
#include "tensor_shape.h"

using ckernel::PackMode;

template <bool untilize, bool tilize>
inline constexpr PackMode llk_test_pack_mode_v = untilize ? PackMode::Untilize
                                                 : tilize ? PackMode::Tilize
                                                          : PackMode::Default;

template <
    DataCopyType type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest            = false,
    bool acc_to_dest               = false>
inline void _llk_math_eltwise_unary_datacopy_wrapper_(
    const std::uint32_t dst_index,
    const std::uint32_t src_format,
    const std::uint32_t dst_format,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    _llk_math_eltwise_unary_datacopy_<type, Dst, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest, acc_to_dest>(
        dst_index, src_format, dst_format, tensor_shape);
}

#ifdef ARCH_WORMHOLE

template <EltwiseBinaryType type, BroadcastType bcast_type, MathFidelity math_fidelity>
inline void _llk_math_eltwise_binary_init_custom_wrapper_(const std::uint32_t num_faces)
{
    static_assert(type == EltwiseBinaryType::ELWSUB, "Wormhole blocked bcast-col reuse supports ELWSUB only");
    static_assert(math_fidelity == MathFidelity::LoFi, "Wormhole ELWSUB supports LoFi only");
    _llk_math_eltwise_binary_init_custom_<type, bcast_type>(num_faces);
}

template <EltwiseBinaryType type, MathFidelity math_fidelity>
inline void _llk_math_bcast_cols_reuse_custom_wrapper_(const std::uint32_t ct_dim, const ckernel::TensorShape& tensor_shape, const std::uint32_t dst_index = 0)
{
    static_assert(type == EltwiseBinaryType::ELWSUB, "Wormhole blocked bcast-col reuse supports ELWSUB only");
    static_assert(math_fidelity == MathFidelity::LoFi, "Wormhole ELWSUB supports LoFi only");
    _llk_math_sub_bcast_cols_reuse_custom_(ct_dim, tensor_shape, dst_index);
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type      = BroadcastType::NONE,
    bool is_int_fpu_en                  = false,
    PackMode pack_mode /*maybe_unused*/ = PackMode::Default,
    bool acc_to_dest                    = false,
    bool exact_col_bcast                = false>
inline void _llk_math_eltwise_unary_datacopy_init_wrapper_(
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t dst_format = 255)
{
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Untilize || pack_mode == PackMode::Tilize,
        "Wormhole B0 LLK tests: math datacopy init wrapper accepts PackMode::Default, PackMode::Untilize, or PackMode::Tilize (tilize is ignored on WH)");
    _llk_math_eltwise_unary_datacopy_init_<type, is_fp32_dest_acc_en, src_b_bcast_type, is_int_fpu_en, acc_to_dest, exact_col_bcast>(tensor_shape, dst_format);
}

template <bool is_fp32_dest_acc_en /*maybe_unused*/, bool transpose_of_faces = true, bool is_32bit = false>
inline void _llk_math_transpose_dest_wrapper_(const std::uint32_t dst_index)
{
    _llk_math_transpose_dest_<transpose_of_faces, is_32bit>(dst_index);
}

inline void _llk_math_reconfig_remap_wrapper_([[maybe_unused]] const bool remap_enable)
{
}

template <std::uint32_t block_ct_dim, bool is_fp32_dest_acc_en = false>
inline void _llk_math_reduce_block_max_row_reinit_wrapper_(const ckernel::TensorShape& tensor_shape)
{
    _llk_math_reduce_block_max_row_init_<block_ct_dim, is_fp32_dest_acc_en>(tensor_shape);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline void _llk_math_matmul_reinit_no_mop_wrapper_(const bool transpose, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    matmul_reinit_no_mop<math_fidelity, THROTTLE_LEVEL>(transpose, ct_dim, rt_dim);
}

#elif defined(ARCH_BLACKHOLE)

template <EltwiseBinaryType type, BroadcastType bcast_type, MathFidelity math_fidelity>
inline void _llk_math_eltwise_binary_init_custom_wrapper_(const std::uint32_t num_faces)
{
    _llk_math_eltwise_binary_init_custom_<type, bcast_type, math_fidelity>(num_faces);
}

template <EltwiseBinaryType type, MathFidelity math_fidelity>
inline void _llk_math_bcast_cols_reuse_custom_wrapper_(const std::uint32_t ct_dim, const ckernel::TensorShape& tensor_shape, const std::uint32_t dst_index = 0)
{
    _llk_math_bcast_cols_reuse_custom_<type, math_fidelity>(ct_dim, tensor_shape, dst_index);
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en             = false,
    PackMode pack_mode             = PackMode::Default,
    bool acc_to_dest               = false,
    bool exact_col_bcast           = false>
inline void _llk_math_eltwise_unary_datacopy_init_wrapper_(
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t dst_format = 255)
{
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Tilize,
        "Blackhole LLK tests: math datacopy init wrapper supports PackMode::Default or PackMode::Tilize");
    _llk_math_eltwise_unary_datacopy_init_<type, is_fp32_dest_acc_en, src_b_bcast_type, is_int_fpu_en, pack_mode, acc_to_dest, exact_col_bcast>(
        tensor_shape, dst_format);
}

template <bool is_fp32_dest_acc_en, bool transpose_of_faces = true, bool is_32bit = false>
inline void _llk_math_transpose_dest_wrapper_(const std::uint32_t dst_index)
{
    _llk_math_transpose_dest_<transpose_of_faces, is_32bit>(dst_index);
}

inline void _llk_math_reconfig_remap_wrapper_(const bool remap_enable)
{
    _llk_math_reconfig_remap_(remap_enable);
}

template <std::uint32_t block_ct_dim /*maybe_unused*/, bool is_fp32_dest_acc_en /*maybe_unused*/ = false>
inline void _llk_math_reduce_block_max_row_reinit_wrapper_([[maybe_unused]] const ckernel::TensorShape& tensor_shape)
{
    reduce_max_row_configure_addrmod_reinit_minimal();
}

// Blackhole's LLK has no matmul_reinit_no_mop; this is the body of the Blackhole llk_api llk_math_matmul_reinit_no_mop.
template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline void _llk_math_matmul_reinit_no_mop_wrapper_(const bool transpose, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    matmul_configure_addrmod_reinit<math_fidelity, THROTTLE_LEVEL>(
        transpose, TILE_R_DIM, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false /*partial_face*/, ct_dim, rt_dim);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

#else
#error "Unsupported architecture"
#endif

#endif // ENV_LLK_INFRA
