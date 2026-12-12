// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: which GPR each thread uses, with ckernel's numbers, so llk-lib and 1.0 code agree on them.

#include <cstdint>

#include "ckernel_gpr_map.h"
#include "hal/utils/issue.h"
#include "llk_lib/platform/issue.h"

namespace llk::gpr
{

inline constexpr std::uint32_t zero = ckernel::p_gpr::ZERO;

namespace unpack
{
inline constexpr std::uint32_t tmp_lo        = ckernel::p_gpr_unpack::TMP_LO;
inline constexpr std::uint32_t face_dim_8x16 = ckernel::p_gpr_unpack::FACE_DIM_8x16;
inline constexpr std::uint32_t face_dim_4x16 = ckernel::p_gpr_unpack::FACE_DIM_4x16;
inline constexpr std::uint32_t face_dim_2x16 = ckernel::p_gpr_unpack::FACE_DIM_2x16;
inline constexpr std::uint32_t face_dim_1x16 = ckernel::p_gpr_unpack::FACE_DIM_1x16;
inline constexpr std::uint32_t tmp0          = ckernel::p_gpr_unpack::TMP0;        // a base address being stepped
inline constexpr std::uint32_t stream_step   = ckernel::p_gpr_unpack::TILE_SIZE_A; // a held walk's streamed-tile step
} // namespace unpack

namespace pack
{
inline constexpr std::uint32_t dest_offset  = ckernel::p_gpr_pack::DEST_OFFSET_LO;
inline constexpr std::uint32_t output_addr  = ckernel::p_gpr_pack::OUTPUT_ADDR;
inline constexpr std::uint32_t tile_header  = ckernel::p_gpr_pack::TILE_HEADER;
inline constexpr std::uint32_t tmp0         = ckernel::p_gpr_pack::TMP0;
inline constexpr std::uint32_t tmp1         = ckernel::p_gpr_pack::TMP1;
inline constexpr std::uint32_t tmp_lo       = ckernel::p_gpr_pack::TMP_LO;
inline constexpr std::uint32_t exp_sec_size = ckernel::p_gpr_pack::EXP0_SEC_SIZE_BFP;
} // namespace pack

// SETDMAREG: the low and high halves of a GPR from the instruction stream. The 16-bit immediate runs into the
// payload-size field of the word, so a run-time value goes to the instruction's own form (its builtin under a
// compiler that has one), never through a decoded run-time word whose size field would not be constant.
template <std::uint32_t Gpr>
inline __attribute__((always_inline)) void set_lo(const std::uint32_t value)
{
    HAL_TT_SETDMAREG(0, value & 0xffff, 0, (Gpr * 2));
}

template <std::uint32_t Gpr>
inline __attribute__((always_inline)) void set_hi(const std::uint32_t value)
{
    HAL_TT_SETDMAREG(0, value & 0xffff, 0, (Gpr * 2) + 1);
}

template <std::uint32_t Gpr>
inline __attribute__((always_inline)) void set(const std::uint32_t value)
{
    set_lo<Gpr>(value);
    set_hi<Gpr>(value >> 16);
}

} // namespace llk::gpr
