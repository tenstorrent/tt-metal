// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "llk_math_common.h"
#include "sanitizer/api.h"

inline std::uint32_t llk_math_get_compute_special_value_flags() {
    SAN_HOOK(unsupported());
    return _llk_math_get_compute_special_value_flags_();
}

inline void llk_math_clear_compute_special_value_flags() {
    SAN_HOOK(unsupported());
    _llk_math_clear_compute_special_value_flags_();
}
