// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "experimental/llk_math_sdpa_fused16.h"
#include "llk_math_common_api.h"
#include "sanitizer/api.h"

template <bool transpose>
inline void llk_math_sdpa_fused16_qk_init(const std::uint32_t ct_dim, const std::uint32_t q_dst_stride) {
    SAN_HOOK(unsupported());
    _llk_math_sdpa_fused16_qk_init_<transpose>(ct_dim, q_dst_stride);
}

inline void llk_math_sdpa_fused16_qk(
    const std::uint32_t dst_index,
    const std::uint32_t q_dst_stride,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const bool mask_chunk,
    const bool post) {
    SAN_HOOK(unsupported());
    _llk_math_sdpa_fused16_qk_(dst_index, q_dst_stride, kt_dim, ct_dim, mask_chunk, post);
}

inline void llk_math_sdpa_fused16_ov_init(const std::uint32_t o_dst_stride) {
    SAN_HOOK(unsupported());
    _llk_math_sdpa_fused16_ov_init_(o_dst_stride);
}

template <std::uint32_t input_granularity>
inline void llk_math_sdpa_fused16_ov(
    const std::uint32_t src_index,
    const std::uint32_t q_src_stride,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t nt_dim) {
    SAN_HOOK(unsupported());
    _llk_math_sdpa_fused16_ov_<input_granularity>(src_index, q_src_stride, dst_index, kt_dim, nt_dim);
}

inline void llk_math_sdpa_fused16_bcast_preamble(const std::uint32_t isrc) {
    SAN_HOOK(unsupported());
    _llk_math_sdpa_fused16_bcast_preamble_(isrc);
}
