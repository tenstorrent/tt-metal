// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The inputs that are not per call, read once from three defines set before any LLK 2.0 header (or defaulted).
//   LLK2_DEST_FP32       0 | 1          16-bit or 32-bit Dest              (default 0)
//   LLK2_MATH_FIDELITY   0 | 2 | 3 | 4  LoFi, HiFi2, HiFi3, HiFi4           (default 0)
//   LLK2_DEST_SECTIONS   2 | 1          the Dest ring: SyncHalf or full     (default 2)

#include <cstdint>

#include "tensor/tensor.h"

#ifndef LLK2_DEST_FP32
#define LLK2_DEST_FP32 0
#endif
#ifndef LLK2_MATH_FIDELITY
#define LLK2_MATH_FIDELITY 0
#endif
#ifndef LLK2_DEST_SECTIONS
#define LLK2_DEST_SECTIONS 2
#endif

static_assert(LLK2_DEST_FP32 == 0 || LLK2_DEST_FP32 == 1, "LLK2_DEST_FP32 must be 0 or 1");
static_assert(
    LLK2_MATH_FIDELITY == 0 || LLK2_MATH_FIDELITY == 2 || LLK2_MATH_FIDELITY == 3 || LLK2_MATH_FIDELITY == 4,
    "LLK2_MATH_FIDELITY must be 0 (LoFi), 2 (HiFi2), 3 (HiFi3) or 4 (HiFi4)");
static_assert(LLK2_DEST_SECTIONS == 2 || LLK2_DEST_SECTIONS == 1, "LLK2_DEST_SECTIONS must be 2 (SyncHalf) or 1 (SyncFull)");

namespace llk
{

struct KernelSettings
{
    bool dest_fp32;
    std::uint32_t math_fidelity;
    std::uint32_t dest_sections = 2;
};

constexpr DataFormat dest_format_for(const KernelSettings& k)
{
    return k.dest_fp32 ? DataFormat::Float32 : DataFormat::Float16_b;
}

inline constexpr KernelSettings kernel_settings {LLK2_DEST_FP32 != 0, LLK2_MATH_FIDELITY, LLK2_DEST_SECTIONS};
inline constexpr DataFormat kernel_dest_format = dest_format_for(kernel_settings);

} // namespace llk
