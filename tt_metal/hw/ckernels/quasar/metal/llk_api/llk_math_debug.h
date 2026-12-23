// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "llk_math_common.h"
#include "sanitizer/api.h"
#include "t6_debug_map.h"

inline std::uint32_t llk_math_get_compute_special_value_flags() {
    SAN_HOOK(unsupported());
    return _llk_math_get_compute_special_value_flags_();
}

template <bool isFpu>
inline std::uint32_t llk_math_extract_compute_special_value_flags(std::uint32_t special_value_flags_reg) {
    // Extract the whole field, including the software-writable FPU bit 7 that A0 hardware never raises.
    constexpr std::uint32_t mask =
        isFpu ? T6_DEBUG_REGS__STICKY_BITS__FPU_STICKY_BITS_bm : T6_DEBUG_REGS__STICKY_BITS__SFPU_STICKY_BITS_bm;
    constexpr std::uint32_t shift =
        isFpu ? T6_DEBUG_REGS__STICKY_BITS__FPU_STICKY_BITS_bp : T6_DEBUG_REGS__STICKY_BITS__SFPU_STICKY_BITS_bp;
    return (special_value_flags_reg & mask) >> shift;
}

inline std::uint32_t llk_math_extract_compute_special_value_flags_packer(std::uint32_t special_value_flags_reg) {
    return (special_value_flags_reg & T6_DEBUG_REGS__STICKY_BITS__PACKER_STICKY_BITS_bm) >>
           T6_DEBUG_REGS__STICKY_BITS__PACKER_STICKY_BITS_bp;
}

inline void llk_math_clear_compute_special_value_flags() {
    SAN_HOOK(unsupported());
    _llk_math_clear_compute_special_value_flags_();
}
